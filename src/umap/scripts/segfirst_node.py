#!/home/patrick/miniconda3/envs/fastsam/bin/python3
"""
segfirst_node: segmentation-first front end of SCOT v1.1 (prototype, 2026-11-25). Plan: .planning/2026-11-25-segfirst/impl_plan.md.

Replaces the U-depth detector (umap_extract) and masktrack_node. Per RGB-D frame:
  1. FastSAM-s "everything" on the frame (stage-1 thread, masktrack's IS.SamPipeline; the worker claims the cached result),
  2. the ROS-free core (segtrack.SegFirstCore): KLT of the labelled points, mask statistics (range = umap_node/max_dist / depth_factor, ground removal from TF,
     mover-size bound) on the stride-4 grid, point-vote association, detections, velocity (1), seeding,
  3. publishes /umap/2D_bounding_boxes then /umap/3D_bounding_boxes, box_ids = persistent track ids (the coarse node pairs them by id: tracker_node/EXTERNAL_IDS),
  4. caches the frame's readings under the stamp and, when the coarse node's tracker/observed_obstacles of that stamp arrives, answers with
     /model_output/velmeas_all (first) and /model_output/obstacles_sam exactly as masktrack_node does (MaskTrackNode._publish is reused).
The worker takes the frame stage 1 is computing (IS.pick_frame), else the NEWEST synced frame, drops the older ones (counted in segfirst_shed.csv.gz) and leaves newer ones queued.

Parameters (relative names resolve in the node's namespace, /v11 in the Arena): umap_node/{camera, depth_factor, camera_frame, max_dist, ground_removal,
ground_z_max, ground_frame, ground_z_offset}, tracker_node/MAX_TRACKER_AGE, kf_log/DIR; private: image_topic, depth_topic, W, fixed_frame, n_min, sigma_floor,
erode_it, seed_quality, log_dir, mask_mode (full | latched | none: the mask image sent in BoundingBoxes3D.mask; plan 3.7 / risk R5),
diag (default false: per-mask fate dump segfirst_diag.csv.gz + segfirst_diag_labels.bin.gz in the log dir, see segtrack.DIAG_COLS; no effect on any output),
viz (default false: debug image of segments / tracks / points on ~viz, sensor_msgs/Image bgr8, every 2nd processed frame; see segviz.py; latched = ids of tracker/dynamic_obstacles).
Logs under the log dir: segfirst_tracks.csv.gz, segfirst_frame.csv.gz, segfirst_shed.csv.gz (columns in segtrack.TRACK_COLS / FRAME_COLS; the last FRAME_COLS are the stall timers, logging only:
ms_qwait callback -> worker start, ms_img / ms_tf_fixed / ms_tf_ground / ms_pre (core.pre, before the claim) / ms_claim (wait for the stage-1 FastSAM after pre; claim_hit 0 = ran inline) / ms_inline (own FastSAM) / ms_mk / ms_core / ms_pubbox / ms_pubsend / ms_lock / ms_diagq,
ms_gap = ms_total minus the timed parts of the worker, ms_logw_prev = the previous frame's log write + flush, obs_* = the coarse-reply callback (_obs_cb) since the previous frame: calls, summed / max ms, max TF ms).
"""
import collections
import gzip
import os
import queue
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

import instsel as IS
import masktrack_node as MT             # FastSAM, its constants and MaskTrackNode._publish (the reply messages are built by masktrack's code)
import segtrack as ST
from segtrack_gpu import TorchMasks
import segviz
from umap.msg import BoundingBoxes2D, BoundingBoxes3D, Obstacles

TOL = 5e-3                               # stamp tolerance between a frame and the coarse message of it
CHI2_3_99 = 11.34                        # the coarse latch's threshold, only used to mirror the latch for mask_mode = latched
CACHE_N = 64


class SegFirstNode:
    # the attributes MaskTrackNode._publish uses: pub, pub_all, n_vel, n_entries, n_pub
    _publish = MT.MaskTrackNode._publish

    def __init__(self):
        self.bridge = CvBridge()
        self.W = rospy.get_param('~W', ST.W_DEFAULT)
        self.fixed_frame = rospy.get_param('~fixed_frame', 'odom')
        self.n_pub_min = rospy.get_param('~n_min', ST.N_PUB_MIN)
        self.mask_mode = str(rospy.get_param('~mask_mode', 'full'))
        self.viz = bool(rospy.get_param('~viz', False))
        self.diag = bool(rospy.get_param('~diag', False))
        self.viz_n = self.viz_ms = 0                        # drawn frames, summed draw + publish ms
        self.dyn_ids = set()                                # ids the coarse tracker has latched (tracker/dynamic_obstacles), only read by the viz
        rgb_topic = rospy.get_param('~image_topic', '/camera/rgb/image_raw')
        depth_topic = rospy.get_param('~depth_topic', '/camera/aligned_depth_to_color/image_raw')
        cam = rospy.get_param('umap_node/camera')
        fx, fy, cx, cy = float(cam['fx']), float(cam['fy']), float(cam['cx']), float(cam['cy'])
        self.depth_factor = float(rospy.get_param('umap_node/depth_factor', 1000.0))
        self.cam_frame = rospy.get_param('umap_node/camera_frame', 'camera_color_optical_frame')
        zmax = ST.zmax_from_params(float(rospy.get_param('umap_node/max_dist', 4500.0)), self.depth_factor)   # NOT masktrack's ZMAX = 6.0
        self.ground_removal = bool(rospy.get_param('umap_node/ground_removal', True))
        ground_z_max = float(rospy.get_param('umap_node/ground_z_max', ST.GROUND_Z_MAX))
        self.ground_frame = rospy.get_param('umap_node/ground_frame', 'odom')
        self.ground_z_offset = float(rospy.get_param('umap_node/ground_z_offset', 0.0))
        max_age = float(rospy.get_param('tracker_node/MAX_TRACKER_AGE', 0.7))
        ST.V_MIN = int(rospy.get_param('~v_min', ST.V_MIN))   # votes for a claim; module default V_MIN (2, tuned 2026-12-03)
        ST.MIN_MASK_VALID_PX = int(rospy.get_param('~min_mask_px', ST.min_mask_px_for(fx)))   # mask-size floor (valid px): 500 at FX_REF, scaled by (fx/FX_REF)^2 (2026-12-02); ~min_mask_px overrides
        self.core = ST.SegFirstCore(fx, fy, cx, cy, zmax, W=self.W, max_track_age=max_age, n_pub_min=self.n_pub_min,
                                    sigma_floor=rospy.get_param('~sigma_floor', ST.SIGMA_FLOOR), erode_it=rospy.get_param('~erode_it', None), min_dist=rospy.get_param('~min_dist', None),
                                    seed_quality=float(rospy.get_param('~seed_quality', 0.001)), ground_z_max=ground_z_max,
                                    n_init=int(rospy.get_param('~n_init', ST.N_INIT)), absorb=bool(rospy.get_param('~absorb', True)), diag=self.diag)   # F1 / F2 (plan section 14)
        self.tracker = str(rospy.get_param('~tracker', 'points'))
        if self.tracker == 'box':      # 2026-12-02 ablation row 1: same segments, SORT-style KF tracker instead of the labelled points (boxtrack.py)
            import boxtrack as BT
            self.diag = self.viz = False
            self.core = BT.BoxTrackCore(fx, fy, cx, cy, zmax, max_track_age=max_age, n_init=int(rospy.get_param('~n_init', ST.N_INIT)), ground_z_max=ground_z_max,
                                        q=float(rospy.get_param('~box_q', BT.Q_DEFAULT)), r=float(rospy.get_param('~box_r', BT.R_DEFAULT)),
                                        sigma_v0=float(rospy.get_param('~box_sigma_v0', BT.SIGMA_V0)), vel_mode=str(rospy.get_param('~box_vel', 'kf')),
                                        W=self.W, sigma_floor=float(rospy.get_param('~sigma_floor', ST.SIGMA_FLOOR)))
            rospy.loginfo('[segfirst] tracker=box (ablation row 1): vel=%s q=%.3f r=%.3f sigma_v0=%.2f n_init=%d W=%.2f', self.core.vel_mode, self.core.q, self.core.r,
                          self.core.sigma_v0, self.core.n_init, self.core.W)
        elif self.tracker != 'points':
            raise ValueError('segfirst_node ~tracker must be points or box, got %r' % self.tracker)
        log_dir = rospy.get_param('~log_dir', rospy.get_param('kf_log/DIR', ''))
        self.logs = self.slog = self.dlog = None
        self.dq = queue.Queue()
        self.n_diag_lost = 0
        self.obs_lock = threading.Lock()                    # stall timers of the coarse-reply callback (_obs_cb): [calls, sum ms, max ms, max TF ms] since the last frame row
        self.obs_acc = [0, 0.0, 0.0, 0.0]
        self.ms_logw_prev = float('nan')
        if log_dir:
            self.logs = ST.SegLogs(log_dir)
            if self.diag:
                self.dlog = ST.DiagLogs(log_dir)
                self.diag_thread = threading.Thread(target=self._diag_loop, daemon=True)
                self.diag_thread.start()
            self.slog = gzip.open(os.path.join(log_dir, 'segfirst_shed.csv.gz'), 'wt', compresslevel=4)
            self.slog.write('stamp,processed_stamp,queue_len\n')
            rospy.on_shutdown(self._close)
        rospy.loginfo('[segfirst] fx=%.2f zmax=%.2f m ground_removal=%s (z_max %.2f, frame %s, offset %.2f) max_track_age=%.2f mask_mode=%s erode_it=%d min_dist=%d min_mask_px=%d',
                      fx, zmax, self.ground_removal, ground_z_max, self.ground_frame, self.ground_z_offset, max_age, self.mask_mode, self.core.erode_it,
                      self.core.min_dist, ST.MIN_MASK_VALID_PX)

        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        from config_manager import ExtractorConfig
        self.model = MT.FastSAM(ExtractorConfig.FASTSAM_WEIGHTS_PATH)
        self.model_lock = threading.Lock()
        self._warm_gpu_kernels()
        self.sam_wait = 5.0
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        self.cond = threading.Condition()
        self.lock = threading.Lock()                        # cache of readings
        self.sp = IS.SamPipeline(cap=4, follow=True)
        self.frames = collections.deque()
        self.cache = collections.OrderedDict()              # stamp -> {tid: (v_fixed, Sigma_fixed, n)}
        self.last_mask = {}                                 # tid -> last full mask image (uint8 0/255)
        self.latched = set()                                # mirror of the coarse latch (mask_mode = latched)
        self.n_frames = self.n_shed = self.n_sam_none = self.n_plane_fail = self.n_pub = self.n_vel = self.n_entries = self.n_replies = self.n_orphans = 0
        self.pub2d = rospy.Publisher('/umap/2D_bounding_boxes', BoundingBoxes2D, queue_size=10)
        self.pub3d = rospy.Publisher('/umap/3D_bounding_boxes', BoundingBoxes3D, queue_size=10)
        self.pub = rospy.Publisher('/model_output/obstacles_sam', Obstacles, queue_size=50)
        self.pub_all = rospy.Publisher('/model_output/velmeas_all', Obstacles, queue_size=50)
        rgb_sub = message_filters.Subscriber(rgb_topic, Image, queue_size=30, buff_size=2 ** 24)
        depth_sub = message_filters.Subscriber(depth_topic, Image, queue_size=30, buff_size=2 ** 24)
        self.sync = message_filters.ApproximateTimeSynchronizer([rgb_sub, depth_sub], queue_size=60, slop=0.02)
        self.sync.registerCallback(self._frame_cb)
        rospy.Subscriber('tracker/observed_obstacles', Obstacles, self._obs_cb, queue_size=100)
        if self.viz:
            self.pub_viz = rospy.Publisher('~viz', Image, queue_size=1)
            rospy.Subscriber('tracker/dynamic_obstacles', Obstacles, self._dyn_cb, queue_size=10)
        threading.Thread(target=self._sam_loop, daemon=True).start()
        threading.Thread(target=self._run, daemon=True).start()
        rospy.loginfo('[segfirst] node running')

    def _warm_gpu_kernels(self):
        """First use of the batched GPU ops (fp16 matmul = cuBLAS handle, sort, max-pool, nonzero) costs a few hundred ms of lazy CUDA initialisation. Pay it here, not inside the first
        frame: a slower first frame would shed more frames at the start of a run and make runs differ by timing alone. No effect on any output."""
        try:
            H, W = 480, 640
            m = torch.zeros((3, H, W), device=self.device)
            m[0, 100:300, 100:300] = 1
            m[1, 150:250, 150:250] = 1
            m[2, 10:200, 400:600] = 1
            tm = TorchMasks(m)
            sel = (np.random.RandomState(0).rand(3, H // 4, W // 4) < 0.5)
            tm.stat_percentiles(np.random.RandomState(1).rand(H // 4, W // 4, 3) + 1.0, ST.gravity_basis(None), sel)
            ovl = np.tril(np.ones((3, 3), bool), -1)
            tm.seed_regions([[0], [1, 2]], [0, 1, 2], ovl, np.ones((H, W), np.uint8), 2)
            torch.cuda.synchronize()
        except Exception as e:
            rospy.logwarn('[segfirst] GPU kernel warm-up failed (harmless): %s', e)

    def _diag_loop(self):
        while True:
            item = self.dq.get()
            if item is None:
                return
            stamp, job, latched = item
            try:
                rows, labels = job.compute()
                for r in rows:
                    if r['tid'] in latched:
                        r['state'] = 'latched'                # mirror of the coarse latch (same rule as mask_mode = latched)
                self.dlog.write(stamp, rows, labels)
                self.dlog.flush()
            except Exception as e:
                rospy.logerr('[segfirst] diag dump of frame %.3f failed: %s', stamp, e)

    def _close(self):
        if self.dlog is not None:
            self.dq.put(None)
            self.diag_thread.join(timeout=20.0)
            rospy.loginfo('[segfirst] diag: %d frames lost (queue full)', self.n_diag_lost)
        for lg in (self.logs, self.slog, self.dlog):
            try:
                lg.close()
            except Exception:
                pass
        rospy.loginfo('[segfirst] frames=%d shed=%d fastsam_none=%d plane_fail=%d published_boxes_msgs=%d replies=%d orphan_replies=%d entries=%d with_velocity=%d',
                      self.n_frames, self.n_shed, self.n_sam_none, self.n_plane_fail, self.n_pub, self.n_replies, self.n_orphans, self.n_entries, self.n_vel)
        if self.viz_n:
            rospy.loginfo('[segfirst] viz: %d frames drawn, mean %.1f ms per drawn frame (draw + publish)', self.viz_n, self.viz_ms / self.viz_n)
        sp = self.sp
        rospy.loginfo('[segfirst] sam_pipeline stage1_runs=%d hits=%d misses=%d replaced_pending=%d', sp.n_run, sp.n_hit, sp.n_miss, sp.n_replaced)

    # ---------------------------------------------------------------- callbacks and threads
    def _frame_cb(self, rgb, depth):
        with self.cond:
            self.frames.append((rgb.header.stamp.to_sec(), rgb, depth, time.time()))   # + arrival time (stall timer ms_qwait)
            while len(self.frames) > 8:                     # nobody can use more than the newest; bound memory if the worker is stuck
                self.frames.popleft()
            self.sp.offer(rgb.header.stamp.to_sec(), rgb)
            self.cond.notify_all()

    def _run_fastsam(self, img):
        with self.model_lock:
            t_s = time.time()
            res = self.model(img, device=self.device, retina_masks=True, conf=MT.SAM_CONF, iou=MT.SAM_IOU, imgsz=MT.SAM_IMGSZ, verbose=False)
            torch.cuda.synchronize()
            return res, 1000 * (time.time() - t_s)

    def _sam_loop(self):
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
                rospy.logerr('[segfirst] stage-1 FastSAM on frame %.3f failed: %s', stamp, e)
            with self.cond:
                self.sp.finish(stamp, val)
                self.cond.notify_all()

    def _sam_claim(self, stamp):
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

    def _run(self):
        while not rospy.is_shutdown():
            with self.cond:
                while not self.frames and not rospy.is_shutdown():
                    self.cond.wait(0.2)
                if rospy.is_shutdown():
                    return
                qlen = len(self.frames)
                fl = list(self.frames)
                k, shed = IS.pick_frame([f[0] for f in fl], self.sp.inflight, self.sp.done)   # follow stage 1: the frame it is computing, else the newest
                dropped = [fl[i][0] for i in shed]
                stamp, rgb, depth, t_arr = fl[k]
                for _ in range(k + 1):                       # shed the older frames and take the chosen one; the newer ones stay queued
                    self.frames.popleft()
                self.n_shed += len(dropped)
                self.sp.mark_done(stamp)
            if dropped and self.slog is not None:
                self.slog.write(''.join('%.6f,%.6f,%d\n' % (s, stamp, qlen) for s in dropped))
                self.slog.flush()
            try:
                self._process(stamp, rgb, depth, t_arr)
            except Exception as e:
                import traceback
                rospy.logerr('[segfirst] frame %.3f failed: %s\n%s', stamp, e, traceback.format_exc())

    # ---------------------------------------------------------------- TF
    def _tf_full(self, target, source, stamp):
        """(R, t, quaternion) of target <- source at stamp, or None."""
        if target == source:
            return np.eye(3), np.zeros(3), (0.0, 0.0, 0.0, 1.0)
        try:
            t = self.tf_buffer.lookup_transform(target, source, rospy.Time.from_sec(stamp), rospy.Duration(0.2))
        except Exception as e:
            rospy.logwarn_throttle(5.0, '[segfirst] TF %s <- %s @ %.3f failed: %s', target, source, stamp, e)
            return None
        q, tr = t.transform.rotation, t.transform.translation
        return Rot.from_quat([q.x, q.y, q.z, q.w]).as_matrix(), np.array([tr.x, tr.y, tr.z]), (q.x, q.y, q.z, q.w)

    # ---------------------------------------------------------------- one frame
    def _process(self, stamp, rgb_msg, depth_msg, t_arr=None):
        t_start = time.time()
        tm = {'ms_qwait': float('nan') if t_arr is None else 1000 * (t_start - t_arr)}
        self.n_frames += 1
        img = self.bridge.imgmsg_to_cv2(rgb_msg, 'bgr8')
        d = self.bridge.imgmsg_to_cv2(depth_msg, 'passthrough').astype(np.float32) / self.depth_factor
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        H, W = gray.shape
        t1 = time.time()
        tm['ms_img'] = 1000 * (t1 - t_start)
        tf_f = self._tf_full(self.fixed_frame, self.cam_frame, stamp)
        tm['ms_tf_fixed'] = 1000 * (time.time() - t1)
        tm['ms_tf_ground'] = 0.0
        T_fc = None if tf_f is None else (tf_f[0], tf_f[1])
        plane = None
        if self.ground_removal:
            t1 = time.time()
            tg = self._tf_full(self.ground_frame, self.cam_frame, stamp)
            tm['ms_tf_ground'] = 1000 * (time.time() - t1)
            if tg is None:
                self.n_plane_fail += 1                     # the extractor skips the frame; here the masks of this frame are not ground-filtered
            else:
                plane = ST.plane_from_tf(*tg[2], tg[1][2], self.ground_z_offset)
        draw = self.viz and self.n_frames % 2 == 0          # debug image: every 2nd processed frame
        self.core.want_viz = draw
        pr = self.core.pre(stamp, gray, d, T_fc, plane)     # mask-independent part of the frame (KLT, grid, valid, seed_valid): runs while stage 1 still computes FastSAM
        tm['ms_pre'] = pr.fr['ms_pre']
        t1 = time.time()
        got = self._sam_claim(stamp)
        tm['ms_claim'] = 1000 * (time.time() - t1)
        tm['claim_hit'] = 0 if got is None else 1
        tm['ms_inline'] = 0.0
        if got is None:
            t1 = time.time()
            got = self._run_fastsam(img)
            tm['ms_inline'] = 1000 * (time.time() - t1)
        res, ms_sam = got
        t1 = time.time()
        has = res is not None and len(res) > 0 and res[0] is not None and res[0].masks is not None
        if has:
            masks = TorchMasks(res[0].masks.data)
        else:
            self.n_sam_none += 1
            masks = ST.NumpyMasks(np.zeros((0, H, W), bool))
        tm['ms_mk'] = 1000 * (time.time() - t1)
        conf = None
        if self.diag and has and res[0].boxes is not None:
            conf = res[0].boxes.conf.cpu().numpy()
        t1 = time.time()
        out = self.core.post(pr, masks, conf)
        t_pub = time.time()
        tm['ms_core'] = 1000 * (t_pub - t1)
        tm['ms_pubbox'], tm['ms_pubsend'] = self._publish_boxes(depth_msg.header.stamp, out, masks, H, W)
        for tid, (v, S, n) in out.readings.items():
            if float(v @ np.linalg.solve(S, v)) >= CHI2_3_99:
                self.latched.add(tid)
        self.latched.intersection_update(self.core.table.tracks)
        for tid in out.dead:
            self.last_mask.pop(tid, None)
        t1 = time.time()
        with self.lock:
            tm['ms_lock'] = 1000 * (time.time() - t1)             # waiting for the lock the coarse-reply callback also takes
            self.cache[stamp] = out.readings
            while len(self.cache) > CACHE_N:
                self.cache.popitem(last=False)
        ms_pub = 1000 * (time.time() - t_pub)
        if draw and out.viz is not None:
            self._publish_viz(rgb_msg, img, out, ms_sam)
        t1 = time.time()
        if self.dlog is not None and out.diag_job is not None:
            if self.dq.qsize() < 200:                          # the dump is computed and written by its own thread, never on the worker's critical path
                self.dq.put((stamp, out.diag_job, frozenset(self.latched)))
            else:
                self.n_diag_lost += 1
        tm['ms_diagq'] = 1000 * (time.time() - t1)
        ms_total = 1000 * (time.time() - t_start)
        if self.logs is not None:
            tm['ms_gap'] = ms_total - sum(tm[k] for k in ('ms_img', 'ms_tf_fixed', 'ms_tf_ground', 'ms_pre', 'ms_claim', 'ms_inline', 'ms_mk', 'ms_core')) - ms_pub - tm['ms_diagq']
            tm['ms_logw_prev'] = self.ms_logw_prev
            with self.obs_lock:
                n_o, s_o, m_o, t_o = self.obs_acc
                self.obs_acc = [0, 0.0, 0.0, 0.0]
            tm.update(obs_n=n_o, obs_ms_sum=s_o, obs_ms_max=m_o, obs_tf_ms_max=t_o)
            t1 = time.time()
            self.logs.write(out, ms_sam=ms_sam, ms_pub=ms_pub, ms_total=ms_total, extra=tm)
            self.logs.flush()
            self.ms_logw_prev = 1000 * (time.time() - t1)

    def _publish_viz(self, rgb_msg, img, out, ms_sam):
        t0 = time.time()
        self.dyn_ids.intersection_update(self.core.table.tracks)
        vis = segviz.draw_viz(img, out.viz, segviz.info_from_frame(out.frame, ms_sam), self.dyn_ids)
        msg = self.bridge.cv2_to_imgmsg(vis, 'bgr8')
        msg.header = rgb_msg.header
        self.pub_viz.publish(msg)
        self.viz_n += 1
        self.viz_ms += 1000 * (time.time() - t0)
        rospy.loginfo_throttle(60.0, '[segfirst] viz: %d frames drawn, mean %.1f ms per drawn frame', self.viz_n, self.viz_ms / self.viz_n)

    def _dyn_cb(self, msg):
        self.dyn_ids.update(int(b) for b in msg.box_ids)    # the coarse latch never reverts: union, pruned to the live tracks at drawing time

    def _publish_boxes(self, stamp, out, masks, H, W):
        t_b = time.time()
        dets = sorted(out.dets, key=lambda x: x.tid)
        b2, b3 = BoundingBoxes2D(), BoundingBoxes3D()
        for b in (b2, b3):
            b.header.stamp = stamp
            b.header.frame_id = self.cam_frame
            b.image_width, b.image_height = W, H
        for x in dets:
            bx, by, bw, bh = x.box
            sx, sy = x.shift
            x0, y0 = int(np.clip(round(bx + sx), 0, W - 1)), int(np.clip(round(by + sy), 0, H - 1))
            x1, y1 = int(np.clip(round(bx + bw + sx), x0 + 1, W)), int(np.clip(round(by + bh + sy), y0 + 1, H))
            b2.box_ids.append(x.tid)
            b2.x.append(x0)
            b2.y.append(y0)
            b2.width.append(x1 - x0)
            b2.height.append(y1 - y0)
            b2.confidence.append(1.0)
            b3.box_ids.append(x.tid)
            b3.x.append(float(x.centre[0]))
            b3.y.append(float(x.centre[1]))
            b3.z.append(float(x.centre[2]))
            b3.width.append(float(x.extent[0]))
            b3.height.append(float(x.extent[1]))
            b3.thickness.append(float(x.extent[2]))
            b3.mask.append(self._mask_msg(x, masks, H, W))
        t_s = time.time()
        self.pub2d.publish(b2)
        self.pub3d.publish(b3)
        self.n_pub += 1
        return 1000 * (t_s - t_b), 1000 * (time.time() - t_s)      # (build the messages incl. the mask images, publish = serialisation + send)

    def _mask_msg(self, x, masks, H, W):
        """The kept FastSAM mask of the detection (plan 3.7): mono8 full image (0 / 255); on a maskless frame the last mask shifted by the points' 2-D displacement.
        mask_mode none, or latched and not (yet) latched: a 1x1 image (only latched tracks reach the CLIP node; risk R5)."""
        send_full = self.mask_mode == 'full' or (self.mask_mode == 'latched' and x.tid in self.latched)
        if not send_full:
            return self.bridge.cv2_to_imgmsg(np.zeros((1, 1), np.uint8), 'mono8')
        if x.has_mask:
            m = np.zeros((H, W), np.uint8)
            for j in x.masks:
                m |= masks.full(j).astype(np.uint8)
            img = m * 255
            self.last_mask[x.tid] = img
        else:
            last = self.last_mask.get(x.tid)
            img = np.zeros((H, W), np.uint8) if last is None else cv2.warpAffine(last, np.float32([[1, 0, x.shift[0]], [0, 1, x.shift[1]]]), (W, H),
                                                                                   flags=cv2.INTER_NEAREST)
        return self.bridge.cv2_to_imgmsg(img, 'mono8')

    # ---------------------------------------------------------------- reply to the coarse node
    def _obs_cb(self, msg):
        t_cb = time.time()
        t_tf = self._obs_cb_body(msg)
        ms = 1000 * (time.time() - t_cb)
        with self.obs_lock:
            a = self.obs_acc
            a[0] += 1
            a[1] += ms
            a[2] = max(a[2], ms)
            a[3] = max(a[3], t_tf)

    def _obs_cb_body(self, msg):
        """The reply to the coarse node; returns the ms spent in its TF lookup (stall timer)."""
        stamp = msg.header.stamp.to_sec()
        t_tf = 0.0
        with self.lock:
            key = next((s for s in reversed(self.cache) if abs(s - stamp) <= TOL), None)
            readings = self.cache.get(key)
        if readings is None:
            self.n_orphans += 1
            self._publish(msg, None)
            return t_tf
        self.n_replies += 1
        R = None
        if readings:
            t1 = time.time()
            tf = self._tf_full(msg.header.frame_id, self.fixed_frame, stamp)
            t_tf = 1000 * (time.time() - t1)
            R = None if tf is None else tf[0]
        vel = {}
        if R is not None:
            for i, bid in enumerate(msg.box_ids):
                r = readings.get(int(bid))
                if r is not None:
                    v, S, n = r
                    vel[i] = (R @ v, R @ S @ R.T, n)
        self._publish(msg, vel)
        return t_tf


def main():
    rospy.init_node('segfirst_node')
    SegFirstNode()
    rospy.spin()


if __name__ == '__main__':
    main()
