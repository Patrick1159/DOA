#!/home/patrick/miniconda3/envs/fastsam/bin/python3
"""
masktrack_node: tracked-point velocity measurement (switch 1, legacy/velmeas).

For every coarse Obstacles message (the input of the v1 SAM node, `tracker/dynamic_obstacles`) it
  1. runs FastSAM-s once in "everything" mode on the RGB frame of the message stamp,
  2. takes, per observed entry, the box-prompt instance (max IoU with the entry's raw 2-D box) and keeps the pixels whose
     depth lies in meas_depth +- thickness/2 +- 0.3 m (the mask of masktrack/r2/track_masks_r2.py),
  3. tracks Shi-Tomasi corners seeded inside the masks with pyramidal KLT + forward-backward check; the point set is global
     per image stream (not keyed by track id) and is updated on every RGB frame,
  4. lifts every point to 3-D with the aligned depth, transforms it with TF into a fixed frame at the point's own frame stamp
     and keeps a per-point history over W seconds,
  5. per entry: v = median over the points now inside the entry's mask (chain >= 0.8 W) of the displacement / dt,
     Sigma = diag(1.4826^2 MAD^2 / n + sigma_floor^2) per axis of the fixed frame, rotated into the frame of the entry
     positions (header.frame_id); published only if n >= n_min.
It publishes /model_output/obstacles_sam = the input entries plus meas_vel, meas_vel_cov, meas_vel_n (under legacy/dyntest stage coarse the input is
tracker/observed_obstacles, every observed track, and the readings are also published on /model_output/velmeas_all). para_aggregate.py (velmeas
mode) merges them with the CLIP message of the same stamp, so the fine stage receives the velocity with its detection.

Processing is a single worker thread that merges the RGB/depth frame stream and the Obstacles stream in stamp order (frame f is
processed once the Obstacles message of stamp f has arrived, or after `obs_wait` seconds), which makes the point state at
the message stamp reproducible. Constants are pre-declared in .planning/2026-11-24-kf-controlled/masktrack_impl_plan.md.

Switch 2 (~instsel, legacy/instsel): the instance of step 2 is chosen by what the fine-stage tracks expect instead of box max-IoU
(masktrack_switch2_design.md): the fine stage publishes /rematch/track_feedback after each fine update; per detection the candidate
instances (FastSAM masks with >= 500 valid pixels inside the box and the depth cut) must have their 3-D median inside the chi2 gate
of a track that also gates the detection centre, and among those the one with the highest cosine to the track's gallery of the
last K = 5 distinct descriptors wins; no candidate track or no eligible instance = switch 1's max-IoU instance. The numpy part is in
instsel.py.
"""
import collections
import gzip
import json
import os
import sys
import threading
import time

import cv2
import numpy as np
import rospy
import torch
import message_filters
import tf2_ros
from cv_bridge import CvBridge
from scipy.spatial.transform import Rotation as Rot
from sensor_msgs.msg import Image

from config_manager import ExtractorConfig
from node_helpers import _OBSTACLE_FIELDS
from umap.msg import Obstacles, TrackFeedbackArray
import instsel as IS

# same torch.load patch as v1 model_manager.py (torch >= 2.6 default weights_only)
_tl = torch.load


def _load(*a, **k):
    k.setdefault('weights_only', False)
    return _tl(*a, **k)


torch.load = _load
sys.path.append(ExtractorConfig.FASTSAM_LIB_PATH)
from fastsam import FastSAM, FastSAMPrompt  # noqa: E402

# ---- pre-declared constants (masktrack_impl_plan.md, masktrack/r2/track_masks_r2.py) ----
SAM_CONF, SAM_IOU, SAM_IMGSZ = 0.35, 0.8, 640
MIN_MASK_VALID_PX = 500
DEPTH_MARGIN = 0.3
ZMIN, ZMAX = 0.2, 6.0
ERODE_K = 5
N_MIN, N_TARGET = 30, 45                        # re-seed below N_MIN points per mask, up to N_TARGET
# pixel-unit constants were fixed on the dev-bag camera (fx_ref); they scale with the focal length of the camera in use (fx / fx_ref)
FX_REF, ERODE_IT_REF, MIN_DIST_REF = 605.3289, 2, 6
FB_THRESH, WIN, LEVELS = 1.0, (21, 21), 3
W_DEFAULT, SPAN_FRAC, N_PUB_MIN, SIGMA_FLOOR = 0.3, 0.8, 10, 0.10
MAD_SCALE = 1.4826
TOL = 5e-3                                      # stamp tolerance between a frame and its Obstacles message (same stamp in practice)
KEEP_NO_MASK_S = 0.5                            # a point not inside any mask for this long is dropped
DD_BUDGET_MS = 66.7                             # diag_dump: the frame period of the 15 Hz Arena camera; ms_over_budget = max(0, ms_total - budget)
DD_CROP_EVERY = 3                               # diag_dump: .npz crops every 3rd processed frame
DD_CROP_MARGIN = 0.2                            # crop = entry box + 20 % of its width / height on each side
DD_COLS = ('stamp', 'idx', 'box_id', 'reason', 'region', 'n_used', 'n_in', 'n_pts_total', 'n_seeded', 'reseed', 'n_fb_rejected', 'n_depth_rejected',
           'max_chain_age_s', 'ms_total', 'ms_over_budget')


class MaskTrackNode:
    def __init__(self):
        self.bridge = CvBridge()
        self.W = rospy.get_param('~W', W_DEFAULT)
        self.n_pub_min = rospy.get_param('~n_min', N_PUB_MIN)
        self.sigma_floor = rospy.get_param('~sigma_floor', SIGMA_FLOOR)
        self.fixed_frame = rospy.get_param('~fixed_frame', 'odom')
        self.obs_wait = rospy.get_param('~obs_wait', 1.5)       # wall seconds to wait for the Obstacles message of a frame
        # load shedding (2026-11-25, default off = byte-identical to before): when the worker is behind, process the NEWEST frame whose coarse message has arrived
        # and drop the older queued frames; their Obstacles messages are published as orphans (no reading, n = 0), so the aggregator's exact-stamp join never waits for them
        self.shed = bool(rospy.get_param('~shed', False))
        # FastSAM pipelining (2026-11-25, default off = the former code path): a stage-1 thread runs FastSAM on the newest arrived frame as soon as the image is here
        # (the network output does not depend on the coarse boxes, only box_prompt does), the worker takes the cached result for its stamp instead of running FastSAM itself
        self.sam_pipeline = bool(rospy.get_param('~sam_pipeline', False))
        self.slog = None
        rgb_topic = rospy.get_param('~image_topic', '/camera/rgb/image_raw')
        depth_topic = rospy.get_param('~depth_topic', '/camera/aligned_depth_to_color/image_raw')
        # intrinsics and depth scale: the config the replay already uses (umap_node), not hardcoded
        cam = rospy.get_param('/umap_node/camera')
        self.fx, self.fy, self.cx, self.cy = float(cam['fx']), float(cam['fy']), float(cam['cx']), float(cam['cy'])
        self.depth_factor = float(rospy.get_param('/umap_node/depth_factor', 1000.0))
        self.cam_frame = rospy.get_param('/umap_node/camera_frame', 'camera_color_optical_frame')
        self.instsel = bool(rospy.get_param('~instsel', False))
        # switch B v2 (legacy/dyntest, stage coarse; flags read from the node's namespace like the C++ nodes): the coarse stage publishes every observed track on
        # tracker/observed_obstacles (the dynamic message then holds only latched tracks), this node reads that one and publishes every reading, per
        # observed entry, on /model_output/velmeas_all for the coarse latch; obstacles_sam is published as before
        self.dyntest = bool(rospy.get_param('legacy/dyntest', False)) and str(rospy.get_param('dyntest/stage', 'coarse')) == 'coarse'
        # Arena (texture-poor sim render): the pre-declared seeding constants are overridable; defaults = the constants above, so nothing changes unless a launch sets them
        # pixel-unit constants derived from fx: scale = fx / FX_REF; dev bag (fx 605.33) gives (2, 6) = the pre-declared values. Explicit ~erode_it / ~seed_quality override.
        self.fx_scale = self.fx / FX_REF
        self.erode_it = int(rospy.get_param('~erode_it', max(1, int(round(ERODE_IT_REF * self.fx_scale)))))
        self.min_dist = max(1, int(round(MIN_DIST_REF * self.fx_scale)))
        self.seed_quality = float(rospy.get_param('~seed_quality', 0.001))
        # 2026-11-24: default 0.01 -> 0.001 (coordinator scot_paperwriting, user keep rule in paired form): the forward-backward check is the trackability test, the relative quality level only a pre-filter. Dev bag +0.0044 EPA@1s in both replay states, nothing worse; Arena ped velocity coverage 12.5 -> 53 %. See .planning/2026-11-24-kf-controlled/masktrack_impl_runs.md "Quality 0.001 arm".
        # diagnostic only (default off): track a grid-free set of corner points over the whole image with the same lift + per-stamp TF path and log their world-frame velocity
        self.diag_static = bool(rospy.get_param('~diag_static', False))
        # diagnostic dump for the pedestrian-failure taxonomy (default off: no extra work, no files): one CSV row per entry per frame (why was there no reading) and every 3rd frame
        # one .npz per entry (RGB crop, mask crop, seeded / tracked / FB-rejected points). Spec: .planning/2026-11-23-arena-difficulty/spec_ped_taxonomy.md "Phase 2".
        self.diag_dump = bool(rospy.get_param('~diag_dump', False))
        self.dd = None                          # gzip CSV of the per-entry rows; None = dump off
        self.dd_dir = ''
        self.dd_budget_ms = float(rospy.get_param('~diag_budget_ms', DD_BUDGET_MS))
        self._dd_klt = None
        self._dd_seed = {}
        log_dir = rospy.get_param('~log_dir', rospy.get_param('/kf_log/DIR', ''))
        self.log = None
        self.dlog = None
        rospy.loginfo('[masktrack] seeding constants: fx=%.2f fx_ref=%.4f scale=%.4f erode_it=%d (kernel %d) min_dist=%d seed_quality=%g',
                      self.fx, FX_REF, self.fx_scale, self.erode_it, ERODE_K, self.min_dist, self.seed_quality)
        if log_dir:
            try:
                with open(os.path.join(log_dir, 'masktrack_seed_consts.json'), 'w') as f:
                    json.dump({'fx': self.fx, 'fx_ref': FX_REF, 'scale': self.fx_scale, 'erode_it': self.erode_it, 'erode_kernel': ERODE_K,
                               'min_dist': self.min_dist, 'seed_quality': self.seed_quality}, f)
            except Exception:
                pass
            self.log = gzip.open(os.path.join(log_dir, 'masktrack.csv.gz'), 'wt', compresslevel=4)
            self.log.write('stamp,idx,box_id,n_pts,vx,vy,vz,var_x,var_y,var_z,mask_area,touch_l,touch_r,touch_t,touch_b,'
                           'n_in_mask,ms_fastsam,ms_klt,ms_total')
            self.log.write((',rule,n_inst,n_cand_tracks,chosen_score,differs_from_maxiou,track_id_best,dt_feedback,ms_instsel,ms_backbone' if self.instsel else '') + '\n')
            if self.shed:
                self.slog = gzip.open(os.path.join(log_dir, 'masktrack_shed.csv.gz'), 'wt', compresslevel=4)
                self.slog.write('stamp,processed_stamp,queue_len\n')
            rospy.on_shutdown(self._close_log)
            if self.diag_static:
                self.dlog = gzip.open(os.path.join(log_dir, 'masktrack_static.csv.gz'), 'wt', compresslevel=4)
                self.dlog.write('stamp,pid,u,v,Xw,Yw,Zw,vx,vy,vz,vcx,vcy,vcz,dt,n_hist,drange\n')

        if self.diag_dump:
            dd_dir = rospy.get_param('~diag_dump_dir', '') or (os.path.join(log_dir, 'masktrack_diag') if log_dir else '')
            if not dd_dir:
                rospy.logerr('[masktrack] diag_dump needs ~diag_dump_dir (or /kf_log/DIR): dump stays off')
            else:
                os.makedirs(os.path.join(dd_dir, 'crops'), exist_ok=True)
                self.dd_dir = dd_dir
                self.dd = gzip.open(os.path.join(dd_dir, 'masktrack_diag.csv.gz'), 'wt', compresslevel=4)
                self.dd.write(','.join(DD_COLS) + '\n')
                rospy.loginfo('[masktrack] diag_dump ON -> %s (budget %.1f ms)', dd_dir, self.dd_budget_ms)
                if not log_dir:
                    rospy.on_shutdown(self._close_log)
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = FastSAM(ExtractorConfig.FASTSAM_WEIGHTS_PATH)
        self.model_lock = threading.Lock()   # one FastSAM predictor object (stateful): never called from two threads at once
        self.sam_wait = 5.0                  # wall seconds the worker waits for a stage-1 run of its own frame that is in flight (then it runs FastSAM itself)
        rospy.loginfo('[masktrack] FastSAM loaded on %s; W=%.2f n_min=%d sigma_floor=%.3f fixed_frame=%s intrinsics fx=%.2f fy=%.2f cx=%.2f cy=%.2f',
                      self.device, self.W, self.n_pub_min, self.sigma_floor, self.fixed_frame, self.fx, self.fy, self.cx, self.cy)

        self.mm = None
        self.fb_lock = threading.Lock()
        self.fb = None                       # latest TrackFeedbackArray
        self.fb_tracks = {}
        self.gallery = IS.Gallery(rospy.get_param('~gallery_k', IS.GALLERY_K))
        self.gate_chi2 = float(rospy.get_param('~gate_chi2', IS.GATE_CHI2))
        self.fb_max_age = float(rospy.get_param('~fb_max_age', IS.MAX_AGE))
        self.rule_n = collections.Counter()
        self.n_diff = 0
        self.n_check = self.n_check_bad = 0
        if self.instsel:
            from model_manager import ModelManager
            ExtractorConfig.RUN_SAM = False          # FastSAM is already loaded here
            ExtractorConfig.RUN_CLIP = True
            ExtractorConfig.BOOST_CLIP = bool(rospy.get_param('~boost_clip', ExtractorConfig.BOOST_CLIP))
            ExtractorConfig.FOREGROUND_ONLY = False
            ExtractorConfig.APPEARANCE_BACKBONE = rospy.get_param('~appearance_backbone', ExtractorConfig.APPEARANCE_BACKBONE)
            for a, n in (('DINOV2_REPO', 'dinov2_repo'), ('DINOV2_WEIGHTS', 'dinov2_weights'), ('DINOV3_DIR', 'dinov3_dir'),
                         ('RESNET50_WEIGHTS', 'resnet50_weights')):
                setattr(ExtractorConfig, a, rospy.get_param('~' + n, getattr(ExtractorConfig, a)))
            self.mm = ModelManager(ExtractorConfig)
            self.min_roi = (int(ExtractorConfig.MIN_ROI_HEIGHT), int(ExtractorConfig.MIN_ROI_WIDTH))
            rospy.loginfo('[masktrack] instsel ON: backbone %s boost=%s gallery K=%d gate chi2 %.2f max feedback age %.2f s',
                          ExtractorConfig.APPEARANCE_BACKBONE, ExtractorConfig.BOOST_CLIP, self.gallery.k, self.gate_chi2, self.fb_max_age)

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        # global point state (image stream): pixel positions, ids, last stamp seen inside a mask; per-point history of fixed-frame positions
        self.prev_gray = None
        self.pts = np.zeros((0, 2), np.float32)
        self.pid = np.zeros(0, np.int64)
        self.last_in_mask = np.zeros(0, np.float64)
        self.hist = {}            # pid -> list of (stamp, np.array(3) fixed-frame position)
        self.next_pid = 0
        # diagnostic point set (diag_static): own pixel positions, ids, history of (stamp, world position, camera-frame position)
        self.dpts = np.zeros((0, 2), np.float32)
        self.dpid = np.zeros(0, np.int64)
        self.dhist = {}
        self.dnext = 0
        self.dprev_gray = None

        self.cond = threading.Condition()
        self.sp = IS.SamPipeline(cap=4) if self.sam_pipeline else None    # before the subscribers: _frame_cb offers frames to it
        self.frames = collections.deque()      # (stamp, rgb Image msg, depth Image msg)
        self.obs = collections.deque()         # Obstacles messages in arrival order
        self.max_obs_stamp = -1.0
        self.n_frames = self.n_obs = self.n_pub = self.n_vel = self.n_entries = self.n_orphans = self.n_shed = 0
        self.n_sam_none = 0                    # frames on which FastSAM returned None

        self.pub = rospy.Publisher('/model_output/obstacles_sam', Obstacles, queue_size=50)
        self.pub_all = rospy.Publisher('/model_output/velmeas_all', Obstacles, queue_size=50) if self.dyntest else None
        rgb_sub = message_filters.Subscriber(rgb_topic, Image, queue_size=30, buff_size=2 ** 24)
        depth_sub = message_filters.Subscriber(depth_topic, Image, queue_size=30, buff_size=2 ** 24)
        self.sync = message_filters.ApproximateTimeSynchronizer([rgb_sub, depth_sub], queue_size=60, slop=0.02)
        self.sync.registerCallback(self._frame_cb)
        rospy.Subscriber('tracker/observed_obstacles' if self.dyntest else 'tracker/dynamic_obstacles', Obstacles, self._obs_cb, queue_size=100)
        if self.dyntest:
            rospy.loginfo('[masktrack] dyntest (coarse latch): reading tracker/observed_obstacles, publishing /model_output/velmeas_all')
        if self.instsel:
            rospy.Subscriber('/rematch/track_feedback', TrackFeedbackArray, self._fb_cb, queue_size=50)
        if self.sam_pipeline:
            self.sam_thread = threading.Thread(target=self._sam_loop, daemon=True)
            self.sam_thread.start()
            rospy.loginfo('[masktrack] sam_pipeline ON: FastSAM stage 1 thread (newest frame, cache of %d results, one model lock)', self.sp.cap)
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()
        rospy.loginfo('[masktrack] node running')

    def _close_log(self):
        try:
            with self.cond:
                self.log.close()
        except Exception:
            pass
        try:
            if self.dlog is not None:
                self.dlog.close()
        except Exception:
            pass
        try:
            if self.dd is not None:
                self.dd.close()
        except Exception:
            pass
        try:
            if self.slog is not None:
                self.slog.close()
        except Exception:
            pass
        rospy.loginfo('[masktrack] frames=%d obstacles_msgs=%d published=%d entries=%d with_velocity=%d orphans=%d',
                      self.n_frames, self.n_obs, self.n_pub, self.n_entries, self.n_vel, self.n_orphans)
        rospy.loginfo('[masktrack] shed=%s frames_processed=%d frames_shed=%d orphans=%d shed_fraction=%.4f', self.shed, self.n_frames, self.n_shed,
                      self.n_orphans, self.n_shed / max(1, self.n_frames + self.n_shed))
        rospy.loginfo('[masktrack] fastsam_none_frames=%d', self.n_sam_none)
        if self.sp is not None:
            sp = self.sp
            rospy.loginfo('[masktrack] sam_pipeline stage1_runs=%d hits=%d misses=%d replaced_pending=%d skipped_stale=%d evicted_unused=%d (stage-1 runs never used by the worker: %d)',
                          sp.n_run, sp.n_hit, sp.n_miss, sp.n_replaced, sp.n_skipped, sp.n_evicted, sp.n_run - sp.n_hit)
        if self.instsel:
            rospy.loginfo('[masktrack] instsel rules %s differs_from_maxiou=%d maxiou-check mismatches %d/%d',
                          dict(self.rule_n), self.n_diff, self.n_check_bad, self.n_check)

    # ---------------------------------------------------------------- callbacks
    def _frame_cb(self, rgb, depth):
        with self.cond:
            self.frames.append((rgb.header.stamp.to_sec(), rgb, depth))
            if self.sp is not None:
                self.sp.offer(rgb.header.stamp.to_sec(), rgb)
            self.cond.notify_all()

    def _obs_cb(self, msg):
        with self.cond:
            self.obs.append(msg)
            self.n_obs += 1
            self.max_obs_stamp = max(self.max_obs_stamp, msg.header.stamp.to_sec())
            self.cond.notify_all()

    def _fb_cb(self, msg):
        tr = {}
        for t in msg.tracks:
            tr[int(t.id)] = (float(t.state_time), np.array(t.x, float), np.array(t.P, float).reshape(6, 6))
        with self.fb_lock:
            if self.fb is not None and msg.header.stamp < self.fb.header.stamp:
                return
            self.fb = msg
            self.fb_tracks = tr
            self.gallery.update((int(t.id), np.array(t.feat, np.float32)) for t in msg.tracks)

    # ---------------------------------------------------------------- worker
    def _run(self):
        while not rospy.is_shutdown():
            with self.cond:
                while not self.frames and not rospy.is_shutdown():
                    self.cond.wait(0.2)
                if rospy.is_shutdown():
                    return
                stamp = self.frames[0][0]
                t_wait = time.time()
                while self.max_obs_stamp < stamp - TOL and time.time() - t_wait < self.obs_wait and not rospy.is_shutdown():
                    self.cond.wait(0.05)
                shed_rows = []                         # (stamp of a shed frame, stamp it was skipped for, queue length)
                if self.shed:
                    k = IS.select_frame([f[0] for f in self.frames], self.max_obs_stamp, TOL)
                    if k > 0:
                        qlen = len(self.frames)
                        dropped = [self.frames.popleft()[0] for _ in range(k)]   # frames older than the newest ready one: discarded
                        stamp = self.frames[0][0]
                        shed_rows = [(s_, stamp, qlen) for s_ in dropped]
                        self.n_shed += k
                _, rgb, depth = self.frames.popleft()
                if self.sp is not None:
                    self.sp.mark_done(stamp)
                mine, orphans, keep = [], [], collections.deque()
                for m in self.obs:
                    s = m.header.stamp.to_sec()
                    if abs(s - stamp) <= TOL:
                        mine.append(m)
                    elif s < stamp - TOL:
                        orphans.append(m)
                    else:
                        keep.append(m)
                self.obs = keep
            if shed_rows and self.slog is not None:
                try:
                    self.slog.write(''.join('%.6f,%.6f,%d\n' % r for r in shed_rows))
                    self.slog.flush()
                except Exception:
                    pass
            for m in orphans:                  # message whose frame was never processed: no velocity
                self.n_orphans += 1
                self._publish(m, None)
                if self.dd is not None:
                    self._dd_skipped(m, 'skipped')
            try:
                self._process_frame(stamp, rgb, depth, mine)
            except Exception as e:
                rospy.logerr('[masktrack] frame %.3f failed: %s', stamp, e)
                import traceback
                rospy.logerr(traceback.format_exc())
                for m in mine:
                    self._publish(m, None)
                    if self.dd is not None:
                        self._dd_skipped(m, 'frame_failed')

    # ---------------------------------------------------------------- FastSAM pipelining (~sam_pipeline)
    def _run_fastsam(self, img):
        """The one FastSAM call (full image, everything mode), serialised by the model lock; returns (res, ms)."""
        with self.model_lock:
            t_s = time.time()
            res = self.model(img, device=self.device, retina_masks=True, conf=SAM_CONF, iou=SAM_IOU, imgsz=SAM_IMGSZ, verbose=False)
            torch.cuda.synchronize()
            return res, 1000 * (time.time() - t_s)

    def _sam_loop(self):
        """Stage 1: FastSAM on the newest arrived frame whenever idle (SamPipeline.take); the result goes to the cache keyed by the frame stamp."""
        bridge = CvBridge()
        while not rospy.is_shutdown():
            with self.cond:
                job = self.sp.take()
                while job is None:
                    if rospy.is_shutdown():
                        return
                    self.cond.wait(0.2)
                    job = self.sp.take()
            stamp, rgb_msg = job
            val = None
            try:
                val = self._run_fastsam(bridge.imgmsg_to_cv2(rgb_msg, 'bgr8'))
            except Exception as e:
                rospy.logerr('[masktrack] stage-1 FastSAM on frame %.3f failed: %s', stamp, e)
            with self.cond:
                self.sp.finish(stamp, val)
                self.cond.notify_all()

    def _sam_claim(self, stamp):
        """(res, ms) of the stage-1 run of this frame (waiting for it if it is in flight), or None = run FastSAM here."""
        deadline = time.time() + self.sam_wait
        with self.cond:
            while True:
                st, val = self.sp.claim(stamp)
                if st == 'hit':
                    return val
                if st == 'miss':
                    return None
                if time.time() > deadline or rospy.is_shutdown():
                    self.sp.n_miss += 1
                    return None
                self.cond.wait(0.05)

    # ---------------------------------------------------------------- geometry helpers
    def _lift_at(self, d, u, v):
        """depth at subpixel (u, v): median of the valid 3x3 around the rounded pixel; camera-frame X, Y, Z or NaNs. (Loop reference; the node uses _lift_pts.)"""
        return IS.lift_at(d, u, v, self.cx, self.cy, self.fx, self.fy, ZMIN, ZMAX)

    def _lift_pts(self, d, uv):
        """_lift_at for every row of uv (n, 2) at once: (n, 3) float64, NaN rows where _lift_at gives NaNs; bit-identical (instsel.lift_points)."""
        return IS.lift_points(d, uv, self.cx, self.cy, self.fx, self.fy, ZMIN, ZMAX)

    def _tf(self, target, source, stamp):
        """rotation (3x3) and translation of target <- source at stamp; None on failure."""
        if target == source:
            return np.eye(3), np.zeros(3)
        try:
            t = self.tf_buffer.lookup_transform(target, source, rospy.Time.from_sec(stamp), rospy.Duration(0.2))
        except Exception as e:
            rospy.logwarn_throttle(5.0, '[masktrack] TF %s <- %s @ %.3f failed: %s', target, source, stamp, e)
            return None
        q = t.transform.rotation
        tr = t.transform.translation
        return Rot.from_quat([q.x, q.y, q.z, q.w]).as_matrix(), np.array([tr.x, tr.y, tr.z])

    def _drop(self, keep):
        for p in self.pid[~keep]:
            self.hist.pop(int(p), None)
        self.pts, self.pid, self.last_in_mask = self.pts[keep], self.pid[keep], self.last_in_mask[keep]

    # ---------------------------------------------------------------- per frame
    def _process_frame(self, stamp, rgb_msg, depth_msg, obs_msgs):
        t_start = time.time()
        self.n_frames += 1
        img = self.bridge.imgmsg_to_cv2(rgb_msg, 'bgr8')
        d = self.bridge.imgmsg_to_cv2(depth_msg, 'passthrough').astype(np.float32) / self.depth_factor
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        T_fc = self._tf(self.fixed_frame, self.cam_frame, stamp)
        if self.dd is not None:
            self._dd_klt, self._dd_seed = None, {}

        # 1. KLT update of the global point set (every frame)
        t_klt0 = time.time()
        if len(self.pts) and self.prev_gray is not None:
            p0 = self.pts.reshape(-1, 1, 2)
            p1, s1, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, p0, None, winSize=WIN, maxLevel=LEVELS)
            p0b, s2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev_gray, p1, None, winSize=WIN, maxLevel=LEVELS)
            fb = np.linalg.norm((p0b - p0).reshape(-1, 2), axis=1)
            p1 = p1.reshape(-1, 2)
            ok = (s1.ravel() == 1) & (s2.ravel() == 1) & (fb < FB_THRESH)
            ok_klt = ok.copy() if self.dd is not None else None
            lifted = np.full((len(ok), 3), np.nan)
            ii = np.where(ok)[0]
            lifted[ii] = self._lift_pts(d, p1[ii])
            ok &= np.isfinite(lifted[:, 2])
            if self.dd is not None:     # diag_dump: what the KLT step rejected this frame (previous / tracked pixel positions)
                self._dd_klt = dict(p0=p0.reshape(-1, 2).copy(), p1=p1.copy(), fb_rej=~ok_klt, depth_rej=ok_klt & ~np.isfinite(lifted[:, 2]))
            if T_fc is None:
                ok &= False                    # no fixed-frame position at this stamp: the chain would be broken
            self.pts = np.where(ok[:, None], p1, self.pts).astype(np.float32)
            gone = ~ok
            for i in np.where(gone)[0]:
                self.hist.pop(int(self.pid[i]), None)
            for i in np.where(ok)[0]:
                self.hist[int(self.pid[i])].append((stamp, T_fc[0] @ lifted[i] + T_fc[1]))
            self.pts, self.pid, self.last_in_mask = self.pts[ok], self.pid[ok], self.last_in_mask[ok]
        # age out points that have not been inside a mask for a while, and trim histories
        if len(self.pts):
            self._drop(stamp - self.last_in_mask <= KEEP_NO_MASK_S)
        t_hist = self.W + 0.15
        for p in self.pid:
            h = self.hist[int(p)]
            while len(h) > 2 and stamp - h[0][0] > t_hist:
                h.pop(0)
        self.prev_gray = gray
        ms_klt = 1000 * (time.time() - t_klt0)

        # 2. entries with a detection this frame: FastSAM once, masks, seeding, velocity
        per_msg = {}
        rows = []
        ms_sam = float('nan')
        has_masks = False
        sam_none = False
        prm = None
        todo = [(m, [i for i in range(len(m.box_ids)) if self._usable(m, i)]) for m in obs_msgs]
        if any(len(ix) for _, ix in todo):
            got = self._sam_claim(stamp) if self.sp is not None else None
            if got is None:
                got = self._run_fastsam(img)
            res, ms_sam = got
            # FastSAM returns None ("No object detected") on some frames. Before 2026-11-25 `res[0].masks` raised here and the worker's except path published the entries of this
            # frame with n = 0, wrote no masktrack.csv rows and skipped the diagnostic point set; the same happens now without the exception (same messages, same rows)
            sam_none = res is None or len(res) == 0 or res[0] is None
            if sam_none:
                self.n_sam_none += 1
            has_masks = (not sam_none) and res[0].masks is not None
            prm = FastSAMPrompt(img[:, :, ::-1].copy(), res, device=self.device) if has_masks else None
        info = {}
        ms_instsel = ms_bb = float('nan')
        if self.instsel and has_masks:
            ms_instsel, ms_bb, sel_masks = self._instsel_masks(stamp, img, d, prm, todo, info)
        d_valid = None
        for m, ix in todo:
            masks = {}
            if self.instsel and has_masks:
                per_msg[id(m)] = sel_masks[id(m)]
                continue
            for i in ix:
                if not has_masks:
                    break
                bx, by, bw, bh = (float(m.box_x[i]), float(m.box_y[i]), float(m.box_width[i]), float(m.box_height[i]))
                am = prm.box_prompt(bbox=[bx, by, bx + bw, by + bh])
                if not len(am):
                    continue
                raw = np.asarray(am[0]).astype(bool)
                z0, th = float(m.meas_depth[i]), float(m.thickness[i])
                lo, hi = z0 - th / 2 - DEPTH_MARGIN, z0 + th / 2 + DEPTH_MARGIN
                if d_valid is None:
                    d_valid = (d > ZMIN) & (d < ZMAX)          # once per frame instead of once per entry (boolean AND: order-free, same mask)
                mm = raw & d_valid & (d >= lo) & (d <= hi)
                if np.count_nonzero(mm) >= MIN_MASK_VALID_PX:
                    masks[i] = mm
            per_msg[id(m)] = masks

        # membership, seeding (once for all masks of the frame)
        all_masks = {}
        for m, ix in todo:
            for i, mm in per_msg[id(m)].items():
                all_masks[(id(m), i)] = mm
        if all_masks and T_fc is not None:
            self._membership_and_seed(stamp, gray, d, all_masks, T_fc)

        # velocity per entry
        dd_ent = {}
        for m, ix in todo:
            masks = per_msg[id(m)]
            vel = {}
            R_of = self._tf(m.header.frame_id, self.fixed_frame, stamp) if masks and T_fc is not None else None
            for i, mm in masks.items():
                out = self._velocity(stamp, mm, R_of) if R_of is not None else (0, None, None, 0)
                n_used, v, Sig, n_in = out
                if self.dd is not None:
                    dd_ent[(id(m), i)] = (n_used, n_in, R_of is None)
                if n_used >= self.n_pub_min:
                    vel[i] = (v, Sig, n_used)
                H, Wd = mm.shape
                rows.append((stamp, i, int(m.box_ids[i]), n_used, v, Sig, int(np.count_nonzero(mm)), bool(mm[:, 0].any()), bool(mm[:, Wd - 1].any()),
                             bool(mm[0].any()), bool(mm[H - 1].any()), n_in, info.get((id(m), i))))
            per_msg[id(m)] = vel
        ms_total = 1000 * (time.time() - t_start)
        if self.log is not None:
            for (s, i, bid, n_used, v, Sig, area, tl, tr_, tt, tb, n_in, inf) in rows:
                vv = v if v is not None else (float('nan'),) * 3
                sd = np.diag(Sig) if Sig is not None else (float('nan'),) * 3
                line = '%.6f,%d,%d,%d,%.5f,%.5f,%.5f,%.6g,%.6g,%.6g,%d,%d,%d,%d,%d,%d,%.2f,%.2f,%.2f' % (
                    s, i, bid, n_used, vv[0], vv[1], vv[2], sd[0], sd[1], sd[2], area, tl, tr_, tt, tb, n_in, ms_sam, ms_klt, ms_total)
                if self.instsel:
                    inf = inf or {}
                    line += ',%s,%d,%d,%.5f,%d,%d,%.5f,%.2f,%.2f' % (
                        inf.get('rule', 'none'), inf.get('n_inst', 0), inf.get('n_cand', 0), inf.get('score', float('nan')),
                        inf.get('diff', 0), inf.get('tid', -1), inf.get('dt', float('nan')), ms_instsel, ms_bb)
                self.log.write(line + '\n')
            self.log.flush()
        for m in obs_msgs:
            self._publish(m, per_msg.get(id(m), {}))
        if self.dd is not None:                # after publishing: the dump never delays a reading
            try:
                self._dd_frame(stamp, img, obs_msgs, todo, all_masks, dd_ent, has_masks, sam_none, ms_total)
            except Exception as e:
                rospy.logwarn_throttle(10.0, '[masktrack] diag_dump failed: %s', e)
        if self.diag_static and not sam_none:
            self._diag_static(stamp, gray, d, T_fc)

    # ---------------------------------------------------------------- diag_dump (taxonomy Phase 2): only called with self.dd not None
    def _dd_inside(self, pts, mm=None, box=None):
        """bool per row of pts (n, 2) float pixel positions: inside the mask mm (pixel rounding as in _membership_and_seed) or, without a mask, inside the box (x0, y0, x1, y1)."""
        n = len(pts)
        if n == 0:
            return np.zeros(0, bool)
        if mm is not None:
            Hh, Ww = mm.shape
            ui = np.clip(np.round(pts[:, 0]).astype(int), 0, Ww - 1)
            vi = np.clip(np.round(pts[:, 1]).astype(int), 0, Hh - 1)
            return (pts[:, 0] >= 0) & (pts[:, 0] < Ww) & (pts[:, 1] >= 0) & (pts[:, 1] < Hh) & mm[vi, ui]
        x0, y0, x1, y1 = box
        return (pts[:, 0] >= x0) & (pts[:, 0] < x1) & (pts[:, 1] >= y0) & (pts[:, 1] < y1)

    def _dd_row(self, vals):
        self.dd.write(','.join('' if v is None else ('%.6f' % v if isinstance(v, float) and k == 0 else ('%.4g' % v if isinstance(v, float) else str(v))) for k, v in enumerate(vals)) + '\n')

    def _dd_skipped(self, m, reason):
        """Entries of a coarse message whose frame was not processed (shed / failed): one row each, no measurements."""
        try:
            s = m.header.stamp.to_sec()
            rows = []
            for i in range(len(m.box_ids)):
                rows.append((s, i, int(m.box_ids[i]), reason, '', 0, 0, len(self.pts), 0, 0, 0, 0, float('nan'), float('nan'), float('nan')))
            for r in rows:
                self._dd_row(r)
            self.dd.flush()
        except Exception:
            pass

    def _dd_frame(self, stamp, img, obs_msgs, todo, all_masks, dd_ent, has_masks, sam_none, ms_total):
        """One CSV row per entry of the frame's messages; every DD_CROP_EVERY-th processed frame one .npz per usable entry.
        reason: ok | few_points (n_in < n_min points inside the mask) | short_span (>= n_min inside, fewer than n_min with a chain >= 0.8 W) | no_tf | no_mask (usable
        entry, FastSAM ran, no mask >= 500 valid px) | fastsam_none | unusable (entry not observed / no box). n_fb_rejected / n_depth_rejected: points the KLT step dropped
        this frame (forward-backward / status; no valid depth) whose previous pixel lies in the region (mask, else box). reseed: n_in < N_MIN (re-seeding attempted)."""
        Hh, Ww = img.shape[:2]
        kl = self._dd_klt
        over = max(0.0, ms_total - self.dd_budget_ms)
        crop_now = (self.n_frames % DD_CROP_EVERY == 0)
        for m, ix in todo:
            for i in range(len(m.box_ids)):
                key = (id(m), i)
                usable = i in ix
                mm = all_masks.get(key)
                bx, by, bw, bh = float(m.box_x[i]), float(m.box_y[i]), float(m.box_width[i]), float(m.box_height[i])
                mx, my = DD_CROP_MARGIN * bw, DD_CROP_MARGIN * bh
                cx0, cy0 = max(int(np.floor(bx - mx)), 0), max(int(np.floor(by - my)), 0)
                cx1, cy1 = min(int(np.ceil(bx + bw + mx)), Ww), min(int(np.ceil(by + bh + my)), Hh)
                if not usable:
                    reason, region = 'unusable', ''
                elif sam_none:
                    reason, region = 'fastsam_none', 'box'
                elif mm is None:
                    reason, region = 'no_mask', 'box'
                else:
                    region = 'mask'
                    n_used, n_in, no_tf = dd_ent.get(key, (0, 0, True))
                    reason = 'no_tf' if no_tf else ('ok' if n_used >= self.n_pub_min else ('few_points' if n_in < self.n_pub_min else 'short_span'))
                sd = self._dd_seed.get(key)
                n_used, n_in, _ = dd_ent.get(key, (0, 0, False))
                n_fb = n_dep = 0
                if usable and kl is not None:
                    rej = self._dd_inside(kl['p0'], mm, (bx, by, bx + bw, by + bh))
                    n_fb, n_dep = int((rej & kl['fb_rej']).sum()), int((rej & kl['depth_rej']).sum())
                age = float('nan')
                if mm is not None and len(self.pts):
                    ins = np.nonzero(self._dd_inside(self.pts, mm))[0]
                    ages = [stamp - self.hist[int(self.pid[j])][0][0] for j in ins if int(self.pid[j]) in self.hist]
                    age = float(max(ages)) if ages else float('nan')
                self._dd_row((stamp, i, int(m.box_ids[i]), reason, region, n_used, n_in, len(self.pts), sd['n_seeded'] if sd else 0, int(sd['reseed']) if sd else 0,
                              n_fb, n_dep, age, ms_total, over))
                if crop_now and usable and cx1 > cx0 and cy1 > cy0:
                    win = np.array([cx0, cy0, cx1, cy1], float)
                    tin = self._dd_inside(self.pts, None, win) if len(self.pts) else np.zeros(0, bool)
                    tracked = self.pts[tin]
                    in_mask = self._dd_inside(tracked, mm) if mm is not None else np.zeros(len(tracked), bool)
                    if kl is not None:
                        rin = self._dd_inside(kl['p0'], None, win)
                        fbm, dpm = rin & kl['fb_rej'], rin & kl['depth_rej']
                        fb_p0, fb_p1, dp_p0 = kl['p0'][fbm], kl['p1'][fbm], kl['p0'][dpm]
                    else:
                        fb_p0 = fb_p1 = dp_p0 = np.zeros((0, 2), np.float32)
                    np.savez(os.path.join(self.dd_dir, 'crops', '%.6f_%d.npz' % (stamp, int(m.box_ids[i]))),
                             stamp=stamp, box_id=int(m.box_ids[i]), box=np.array([bx, by, bw, bh]), origin=np.array([cx0, cy0]), reason=reason,
                             rgb=img[cy0:cy1, cx0:cx1], mask=(mm[cy0:cy1, cx0:cx1] if mm is not None else np.zeros((cy1 - cy0, cx1 - cx0), bool)),
                             seeds=(sd['seeds'] if sd and sd['seeds'] is not None else np.zeros((0, 2), np.float32)),
                             tracked=tracked, tracked_in_mask=in_mask, fb_rej_p0=fb_p0, fb_rej_p1=fb_p1, depth_rej_p0=dp_p0)
        self.dd.flush()

    # ---------------------------------------------------------------- diagnostic: velocity of tracked points on the whole image (ego-motion check)
    def _diag_static(self, stamp, gray, d, T_fc):
        """Same machinery as the mask points (KLT forward-backward, lift with the aligned depth, TF into the fixed frame at THIS frame's stamp, v from the history
        sample closest to stamp - W among samples at least 0.8 W old), for corner points seeded over the whole image instead of inside masks. Logs one row per point
        with a chain per frame: world-frame velocity (vx, vy, vz) and, for contrast, the camera-frame displacement rate (vcx, vcy, vcz) = what a single transform at the
        latest stamp would give. Points on static structure have world velocity ~ 0; which points are static is decided offline from the GT."""
        H, Wd = gray.shape
        ok_tf = T_fc is not None
        if len(self.dpts) and self.dprev_gray is not None:
            p0 = self.dpts.reshape(-1, 1, 2)
            p1, s1, _ = cv2.calcOpticalFlowPyrLK(self.dprev_gray, gray, p0, None, winSize=WIN, maxLevel=LEVELS)
            p0b, s2, _ = cv2.calcOpticalFlowPyrLK(gray, self.dprev_gray, p1, None, winSize=WIN, maxLevel=LEVELS)
            fb = np.linalg.norm((p0b - p0).reshape(-1, 2), axis=1)
            p1 = p1.reshape(-1, 2)
            ok = (s1.ravel() == 1) & (s2.ravel() == 1) & (fb < FB_THRESH) & ok_tf
            lifted = np.full((len(ok), 3), np.nan)
            ii = np.where(ok)[0]
            lifted[ii] = self._lift_pts(d, p1[ii])
            ok &= np.isfinite(lifted[:, 2])
            for i in np.where(~ok)[0]:
                self.dhist.pop(int(self.dpid[i]), None)
            rows = []
            for i in np.where(ok)[0]:
                pid = int(self.dpid[i])
                xc = lifted[i]
                xw = T_fc[0] @ xc + T_fc[1]
                h = self.dhist[pid]
                h.append((stamp, xw, xc))
                while len(h) > 2 and stamp - h[0][0] > self.W + 0.15:
                    h.pop(0)
                cand = [(abs(s - (stamp - self.W)), j) for j, (s, _, _) in enumerate(h) if stamp - s >= SPAN_FRAC * self.W - 1e-9]
                if cand:
                    j = min(cand)[1]
                    dt = stamp - h[j][0]
                    v = (xw - h[j][1]) / dt
                    vc = (xc - h[j][2]) / dt
                    ui, vi = int(round(p1[i, 0])), int(round(p1[i, 1]))
                    nb = d[max(vi - 3, 0):vi + 4, max(ui - 3, 0):ui + 4]
                    nb = nb[np.isfinite(nb) & (nb > ZMIN) & (nb < ZMAX)]
                    drange = float(nb.max() - nb.min()) if len(nb) else float('nan')   # depth range in the 7x7 window: large = depth discontinuity (occluding edge)
                    rows.append('%.6f,%d,%.1f,%.1f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%d,%.3f' % (
                        stamp, pid, p1[i, 0], p1[i, 1], xw[0], xw[1], xw[2], v[0], v[1], v[2], vc[0], vc[1], vc[2], dt, len(h), drange))
            if self.dlog is not None and rows:
                self.dlog.write('\n'.join(rows) + '\n')
                self.dlog.flush()
            self.dpts = np.where(ok[:, None], p1, self.dpts).astype(np.float32)[ok]
            self.dpid = self.dpid[ok]
        # seed up to 80 corners over the image (not near existing points, valid depth, 20 px border)
        if ok_tf and len(self.dpts) < 80:
            m = np.zeros((H, Wd), np.uint8)
            m[20:H - 20, 20:Wd - 20] = ((d[20:H - 20, 20:Wd - 20] > 0.5) & (d[20:H - 20, 20:Wd - 20] < 5.5)).astype(np.uint8)
            for p in self.dpts:
                cv2.circle(m, (int(round(p[0])), int(round(p[1]))), 12, 0, -1)
            cn = cv2.goodFeaturesToTrack(gray, maxCorners=80 - len(self.dpts), qualityLevel=0.01, minDistance=12, mask=m, blockSize=5)
            if cn is not None:
                cnp = cn.reshape(-1, 2)
                for p, xc in zip(cnp, self._lift_pts(d, cnp)):
                    if np.isfinite(xc[2]):
                        self.dpts = np.vstack([self.dpts, p[None].astype(np.float32)])
                        self.dpid = np.append(self.dpid, self.dnext)
                        self.dhist[self.dnext] = [(stamp, T_fc[0] @ xc + T_fc[1], xc)]
                        self.dnext += 1
        self.dprev_gray = gray

    # ---------------------------------------------------------------- switch 2: track-guided instance selection
    @staticmethod
    def _maxiou_index(masks, bbox):
        """Index of the FastSAM instance with the highest IoU with the box: the argmax of FastSAMPrompt.box_prompt, same arithmetic."""
        h, w = masks.shape[1], masks.shape[2]
        b = [round(bbox[0]) if round(bbox[0]) > 0 else 0, round(bbox[1]) if round(bbox[1]) > 0 else 0,
             round(bbox[2]) if round(bbox[2]) < w else w, round(bbox[3]) if round(bbox[3]) < h else h]
        bbox_area = (b[3] - b[1]) * (b[2] - b[0])
        masks_area = torch.sum(masks[:, b[1]:b[3], b[0]:b[2]], dim=(1, 2))
        orig_area = torch.sum(masks, dim=(1, 2))
        ious = masks_area / (bbox_area + orig_area - masks_area)
        return int(torch.argmax(ious))

    def _to_fb(self, p, src, dst, stamp):
        if src == dst:
            return np.asarray(p, float)
        T = self._tf(dst, src, stamp)
        return None if T is None else T[0] @ np.asarray(p, float) + T[1]

    def _instsel_masks(self, stamp, img, d, prm, todo, info):
        """Per usable entry the mask of the selected instance (depth cut as in switch 1); fills info[(id(msg), i)] with the log fields.
        Returns (ms_instsel, ms_backbone, {id(msg): {i: mask}}). ms_instsel = candidate enumeration + 3-D medians + one batched backbone pass + scoring."""
        masks_t = prm.results[0].masks.data
        Hh, Ww = d.shape
        out = {id(m): {} for m, _ in todo}
        with self.fb_lock:
            fb, fb_tracks, gal = self.fb, dict(self.fb_tracks), self.gallery.copy()
        preds = IS.predict_tracks(fb_tracks, stamp, self.fb_max_age) if fb is not None else {}
        dt_fb_msg = (stamp - fb.header.stamp.to_sec()) if fb is not None else float('nan')
        if fb is not None:
            rfn = lambda z: IS.meas_R(z, fb.legacy_R, fb.a_d, fb.b_d, fb.a_l, fb.b_l)
        t_sel = 0.0
        jobs = []                 # one per usable entry
        crops, crop_ref = [], []
        for m, ix in todo:
            for i in ix:
                bx, by, bw, bh = (float(m.box_x[i]), float(m.box_y[i]), float(m.box_width[i]), float(m.box_height[i]))
                z0, th = float(m.meas_depth[i]), float(m.thickness[i])
                lo, hi = z0 - th / 2 - DEPTH_MARGIN, z0 + th / 2 + DEPTH_MARGIN
                depth_ok = (d > ZMIN) & (d < ZMAX) & (d >= lo) & (d <= hi)
                if masks_t.shape[1:] != d.shape:
                    rospy.logwarn_throttle(10.0, '[masktrack] instsel: mask shape %s != image %s; using max-IoU', tuple(masks_t.shape[1:]), d.shape)
                    k1 = None
                else:
                    k1 = self._maxiou_index(masks_t, [bx, by, bx + bw, by + bh])
                    if self.n_check < 30:      # one-off check that the replicated max-IoU index equals box_prompt's mask
                        am = prm.box_prompt(bbox=[bx, by, bx + bw, by + bh])
                        self.n_check += 1
                        if not (len(am) and np.array_equal(np.asarray(am[0]).astype(bool), masks_t[k1].cpu().numpy().astype(bool))):
                            self.n_check_bad += 1
                job = dict(m=m, i=i, k1=k1, depth_ok=depth_ok, rule='fallback_no_track', n_inst=0, n_cand=0, score=float('nan'), tid=-1,
                           dt=dt_fb_msg, inst=[])
                jobs.append(job)
                if k1 is None or not preds:
                    continue
                t0 = time.time()
                zj = self._to_fb((float(m.meas_x[i]), float(m.meas_y[i]), float(m.meas_z[i])), m.header.frame_id, fb.header.frame_id, stamp)
                cand = IS.candidate_tracks(zj, z0, preds, rfn, self.gate_chi2) if zj is not None and np.all(np.isfinite(zj)) else []
                job['n_cand'] = len(cand)
                if cand:
                    job['rule'] = 'fallback_no_eligible'
                    x0, y0 = max(int(np.floor(bx)), 0), max(int(np.floor(by)), 0)
                    x1, y1 = min(int(np.ceil(bx + bw)), Ww), min(int(np.ceil(by + bh)), Hh)
                    if x1 > x0 and y1 > y0:
                        v = depth_ok[y0:y1, x0:x1]
                        sub_t = masks_t[:, y0:y1, x0:x1] > 0
                        cnt = (sub_t & torch.from_numpy(v).to(sub_t.device)).sum(dim=(1, 2)).cpu().numpy()
                        ks = np.where(cnt >= MIN_MASK_VALID_PX)[0]
                        job['n_inst'] = int(len(ks))
                        if len(ks):
                            dev = sub_t.device
                            vt = torch.from_numpy(v).to(dev)
                            subs = sub_t[torch.from_numpy(ks).to(dev)] & vt                   # (K, h, w) restricted instance masks
                            Zt = torch.from_numpy(np.ascontiguousarray(d[y0:y1, x0:x1])).to(dev)
                            xs_g = (torch.arange(x0, x1, device=dev, dtype=torch.float32) - self.cx)[None, :] * Zt / self.fx
                            ys_g = (torch.arange(y0, y1, device=dev, dtype=torch.float32) - self.cy)[:, None] * Zt / self.fy
                            med = torch.stack([torch.stack([torch.median(xs_g[sm]), torch.median(ys_g[sm]), torch.median(Zt[sm])]) for sm in subs]).cpu().numpy()
                            rows_any = subs.any(dim=2).cpu().numpy()                          # (K, h)
                            cols_any = subs.any(dim=1).cpu().numpy()                          # (K, w)
                            for q, k in enumerate(ks):
                                mk = self._to_fb(med[q].astype(float), self.cam_frame, fb.header.frame_id, stamp)
                                if mk is None:
                                    continue
                                tids = IS.instance_tracks(mk, cand, preds, rfn, self.gate_chi2)
                                if not tids:
                                    continue
                                yy, xx = np.nonzero(rows_any[q])[0], np.nonzero(cols_any[q])[0]
                                ch, cw = yy[-1] - yy[0] + 1, xx[-1] - xx[0] + 1
                                if ch < self.min_roi[0] or cw < self.min_roi[1]:
                                    continue
                                crop_ref.append((len(jobs) - 1, int(k), tids))
                                crops.append(img[y0 + yy[0]:y0 + yy[-1] + 1, x0 + xx[0]:x0 + xx[-1] + 1])
                t_sel += time.time() - t0
        t0 = time.time()
        feats = None
        t_bb = 0.0
        if crops:
            feats = self.mm.extract_appearance_features_batch(crops, boost=self.mm.config.BOOST_CLIP)
            torch.cuda.synchronize()
            t_bb = time.time() - t0
        if feats is not None:
            for (jb, k, tids), f in zip(crop_ref, feats):
                jobs[jb]['inst'].append((k, IS.score_instance(f, tids, gal)))
        for job in jobs:
            m, i, k1 = job['m'], job['i'], job['k1']
            kc = k1
            if job['inst']:
                bi = IS.choose([s for _, s in job['inst']])
                if bi is not None:
                    kc = job['inst'][bi][0]
                    job['rule'] = 'gated'
                    job['score'], job['tid'] = job['inst'][bi][1]
                    job['dt'] = preds[job['tid']][2]
            if kc is None:
                continue
            mm = masks_t[kc].cpu().numpy().astype(bool) & job['depth_ok']
            diff = int(kc != k1) if k1 is not None else 0
            if int(mm.sum()) >= MIN_MASK_VALID_PX:
                out[id(m)][i] = mm
                info[(id(m), i)] = dict(rule=job['rule'], n_inst=job['n_inst'], n_cand=job['n_cand'], score=job['score'], diff=diff,
                                        tid=job['tid'], dt=job['dt'])
                self.rule_n[job['rule']] += 1
                self.n_diff += diff
        t_sel += time.time() - t0
        return 1000 * t_sel, 1000 * t_bb, out

    @staticmethod
    def _usable(m, i):
        try:
            return bool(m.observed[i]) and float(m.box_width[i]) > 0 and float(m.box_height[i]) > 0 and np.isfinite(m.meas_depth[i])
        except Exception:
            return False

    def _membership_and_seed(self, stamp, gray, d, masks, T_fc):
        H, Wd = gray.shape
        inside = {}
        any_in = np.zeros(len(self.pts), bool)
        if len(self.pts):
            ui = np.clip(np.round(self.pts[:, 0]).astype(int), 0, Wd - 1)
            vi = np.clip(np.round(self.pts[:, 1]).astype(int), 0, H - 1)
            inimg = (self.pts[:, 0] >= 0) & (self.pts[:, 0] < Wd) & (self.pts[:, 1] >= 0) & (self.pts[:, 1] < H)
            for k, mm in masks.items():
                inside[k] = inimg & mm[vi, ui]
                any_in |= inside[k]
            self.last_in_mask[any_in] = stamp
        # re-seed: per mask, keep at least N_MIN points
        for k, mm in masks.items():
            n_in = int(inside[k].sum()) if k in inside else 0
            if self.dd is not None:
                self._dd_seed[k] = dict(n_in=n_in, reseed=n_in < N_MIN, n_seeded=0, seeds=None)
            if n_in >= N_MIN:
                continue
            er = cv2.erode(mm.astype(np.uint8), np.ones((ERODE_K, ERODE_K), np.uint8), iterations=self.erode_it)
            for p in self.pts[inside[k]] if k in inside else []:
                cv2.circle(er, (int(round(p[0])), int(round(p[1]))), self.min_dist, 0, -1)
            cn = cv2.goodFeaturesToTrack(gray, maxCorners=N_TARGET - n_in, qualityLevel=self.seed_quality, minDistance=self.min_dist, mask=er, blockSize=5)
            if cn is None:
                continue
            new_p, new_x = [], []
            cnp = cn.reshape(-1, 2)
            for p, X in zip(cnp, self._lift_pts(d, cnp)):
                if np.isfinite(X[2]):
                    new_p.append(p)
                    new_x.append(T_fc[0] @ X + T_fc[1])
            if not new_p:
                continue
            if self.dd is not None:
                self._dd_seed[k].update(n_seeded=len(new_p), seeds=np.array(new_p, np.float32))
            ids = np.arange(self.next_pid, self.next_pid + len(new_p))
            self.next_pid += len(new_p)
            self.pts = np.vstack([self.pts, np.array(new_p, np.float32)])
            self.pid = np.concatenate([self.pid, ids])
            self.last_in_mask = np.concatenate([self.last_in_mask, np.full(len(new_p), stamp)])
            for q, x in zip(ids, new_x):
                self.hist[int(q)] = [(stamp, x)]
            # the new seeds are inside this mask (and possibly others): make later masks of this frame see them
            for kk, m2 in masks.items():
                u2 = np.clip(np.round(np.array(new_p)[:, 0]).astype(int), 0, Wd - 1)
                v2 = np.clip(np.round(np.array(new_p)[:, 1]).astype(int), 0, H - 1)
                add = m2[v2, u2]
                inside[kk] = np.concatenate([inside.get(kk, np.zeros(len(self.pts) - len(new_p), bool)), add])

    def _velocity(self, stamp, mm, R_of):
        """(n_used, v_out (3,), Sigma_out (3,3), n_inside) for one mask at `stamp`."""
        H, Wd = mm.shape
        if not len(self.pts):
            return 0, None, None, 0
        ui = np.clip(np.round(self.pts[:, 0]).astype(int), 0, Wd - 1)
        vi = np.clip(np.round(self.pts[:, 1]).astype(int), 0, H - 1)
        sel = np.where((self.pts[:, 0] >= 0) & (self.pts[:, 0] < Wd) & (self.pts[:, 1] >= 0) & (self.pts[:, 1] < H) & mm[vi, ui])[0]
        vs = []
        for i in sel:
            h = self.hist.get(int(self.pid[i]))
            if not h or abs(h[-1][0] - stamp) > 1e-6:
                continue
            cand = [(abs(s - (stamp - self.W)), j) for j, (s, _) in enumerate(h) if stamp - s >= SPAN_FRAC * self.W - 1e-9]
            if not cand:
                continue
            j = min(cand)[1]
            dt = stamp - h[j][0]
            vs.append((h[-1][1] - h[j][1]) / dt)
        n = len(vs)
        if n == 0:
            return 0, None, None, len(sel)
        vs = np.array(vs)
        med = np.median(vs, axis=0)
        mad = np.median(np.abs(vs - med), axis=0)
        var = (MAD_SCALE ** 2) * mad ** 2 / n + self.sigma_floor ** 2
        R = R_of[0]
        return n, R @ med, R @ np.diag(var) @ R.T, len(sel)

    # ---------------------------------------------------------------- output
    def _publish(self, m, vel):
        """Slim copy of the input entries (header + standard fields) plus the velocity fields. vel: {entry idx: (v, Sigma, n)} or None."""
        if not len(m.box_ids):
            return   # the CLIP node does not publish empty messages either; an unpaired message would only sit in the aggregator queue
        out = Obstacles()
        out.header = m.header
        for attr in _OBSTACLE_FIELDS:
            setattr(out, attr, getattr(m, attr))
        n = len(m.box_ids)
        mv, mc, mn = [], [], []
        for i in range(n):
            if vel is not None and i in vel:
                v, Sig, k = vel[i]
                mv.extend(float(x) for x in v)
                mc.extend(float(x) for x in Sig.ravel())
                mn.append(int(k))
                self.n_vel += 1
            else:
                mv.extend([0.0] * 3)
                mc.extend([0.0] * 9)
                mn.append(0)
        self.n_entries += n
        out.meas_vel, out.meas_vel_cov, out.meas_vel_n = mv, mc, mn
        if self.pub_all is not None:   # the light message first: the coarse latch waits for it
            lite = Obstacles()
            lite.header = m.header
            lite.box_ids = list(m.box_ids)
            lite.meas_vel, lite.meas_vel_cov, lite.meas_vel_n = mv, mc, mn
            self.pub_all.publish(lite)
        self.pub.publish(out)
        self.n_pub += 1


def main():
    rospy.init_node('masktrack_node')
    MaskTrackNode()
    rospy.spin()


if __name__ == '__main__':
    main()
