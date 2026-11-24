#!/usr/bin/env python3
"""Appearance worker (SCOT v2, D2-B).

Tracker -> AppearanceRequest (stamp, det_ids, 2D boxes, depth range) -> this node ->
AppearanceResult (stamp, det_ids, valid flags, L2-normalised CLIP ViT-B/32 embeddings).

Differences to the v1 para_clipnode.py (which stays untouched):
  * crops are taken from the image with the SAME header.stamp as the request (ring buffer),
    not from the latest image;
  * the foreground mask comes from the depth image of that stamp and the depth range in the
    request (no FastSAM);
  * a crop that cannot be produced gives valid=False (no evidence), never a dummy feature;
  * all crops of the pending requests go through CLIP in one FP16 batch;
  * at most `max_pending` requests are queued (oldest dropped, counted).

Readiness: the latched /scot/appearance_ready (std_msgs/Bool) is False while the model loads and
warms up and turns True only when the subscribers and the worker thread are up. Consumers (the run
harness) wait for it; nobody needs to send a dummy request to "wake the worker up".

All logic that does not need ROS/torch is in appearance_core.py (unit-tested).
Model loading mirrors model_manager.py: clip.load(<name>, device=...) with the default
~/.cache/clip download root, then the model's own `preprocess` transform on a PIL RGB image.
"""

import os
import sys
import threading
import time

import cv2
import numpy as np
import rospy
import torch
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, Float32MultiArray

from umap.msg import AppearanceRequest, AppearanceResult

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import appearance_core as core  # noqa: E402

# order of the fields in the ~stats Float32MultiArray (cumulative counters unless noted)
STATS_FIELDS = (
    "batch_crops",        # [this batch] number of crops in the CLIP forward
    "batch_requests",     # [this batch] number of requests answered by it
    "clip_ms",            # [this batch] preprocess + forward + normalise
    "latency_wall_ms",    # [this batch, max over requests] request arrival -> publish (wall)
    "latency_stamp_ms",   # [this batch, max over requests] ros time now - header.stamp
    "requests_total",
    "dropped_total",      # requests dropped by max_pending
    "no_rgb_total",       # requests whose same-stamp rgb image was not available
    "no_depth_total",     # requests whose same-stamp depth image was not available
    "crops_total",
    "crops_invalid_total",
)


class AppearanceWorker(object):
    def __init__(self):
        p = rospy.get_param
        self.rgb_topic = p("~rgb_topic", "/d400/color/image_raw")
        self.depth_topic = p("~depth_topic", "/d400/aligned_depth_to_color/image_raw")
        self.request_topic = p("~request_topic", "/scot/appearance_request")
        self.result_topic = p("~result_topic", "/scot/appearance_result")
        self.ring_seconds = float(p("~ring_seconds", 1.0))
        self.ring_max_items = int(p("~ring_max_items", 60))
        self.max_pending = int(p("~max_pending", 4))
        self.max_batch = int(p("~max_batch", 8))
        self.wait_image_s = float(p("~wait_image_s", 0.2))
        self.use_depth_mask = bool(p("~use_depth_mask", True))
        self.depth_int_scale = float(p("~depth_int_scale", 0.001))
        self.min_box_w = int(p("~min_box_w", 10))
        self.min_box_h = int(p("~min_box_h", 10))
        self.min_fg_frac = float(p("~min_fg_frac", 0.10))
        self.clip_model_name = p("~clip_model", "ViT-B/32")
        self.fp16 = bool(p("~fp16", True))
        self.preprocess_mode = p("~preprocess_mode", "clip")   # "clip" | "pad"
        self.boost_half = bool(p("~boost_half", False))
        self.warmup = bool(p("~warmup", True))
        # Largest batch the warm-up covers. A batch holds at most max_batch crops, except a single
        # request with more crops than that (the tracker sends <= app_max_per_frame per request):
        # set this to max(max_batch, app_max_per_frame) if the tracker's limit is higher.
        self.warmup_max_batch = int(p("~warmup_max_batch", self.max_batch))
        self.ready_topic = p("~ready_topic", "/scot/appearance_ready")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.preprocess_mode not in ("clip", "pad"):
            raise ValueError("preprocess_mode must be 'clip' or 'pad'")

        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.rgb_ring = core.StampRingBuffer(self.ring_seconds, self.ring_max_items)
        self.depth_ring = core.StampRingBuffer(self.ring_seconds, self.ring_max_items)
        self.queue = core.PendingQueue(self.max_pending)

        self.n_requests = 0
        self.n_no_rgb = 0
        self.n_no_depth = 0
        self.n_crops = 0
        self.n_crops_invalid = 0

        # latched readiness flag: False now (worker exists, model not usable yet), True at the end of __init__
        self.ready_pub = rospy.Publisher(self.ready_topic, Bool, queue_size=1, latch=True)
        self.ready_pub.publish(Bool(data=False))
        self._warmed = set()                  # batch sizes that went through the model at least once
        self._in_warmup = False
        self._load_model()

        self.result_pub = rospy.Publisher(self.result_topic, AppearanceResult, queue_size=10)
        self.stats_pub = rospy.Publisher("~stats", Float32MultiArray, queue_size=10)
        # buff_size must exceed one serialized frame, else rospy's 64 KB socket buffer backs
        # up (same fix as para_clipnode.py).
        self.rgb_sub = rospy.Subscriber(self.rgb_topic, Image, self._on_rgb,
                                        queue_size=2, buff_size=2 ** 24)
        if self.use_depth_mask:
            self.depth_sub = rospy.Subscriber(self.depth_topic, Image, self._on_depth,
                                              queue_size=2, buff_size=2 ** 24)
        self.req_sub = rospy.Subscriber(self.request_topic, AppearanceRequest, self._on_request,
                                        queue_size=10)

        self._thread = threading.Thread(target=self._loop, name="appearance_loop")
        self._thread.daemon = True
        self._thread.start()
        self.ready_pub.publish(Bool(data=True))
        rospy.loginfo("appearance_worker ready: %s on %s (fp16=%s, preprocess=%s, dim=%d, warmed batch sizes %s)",
                      self.clip_model_name, self.device, self.fp16, self.preprocess_mode, self.dim,
                      sorted(self._warmed))

    # ------------------------------------------------------------------ model (mirrors v1)

    def _load_model(self):
        import clip
        import PIL.Image
        self._PIL = PIL.Image
        rospy.loginfo("Loading CLIP %s on %s ...", self.clip_model_name, self.device)
        # same call as model_manager.py; clip.load returns an fp16 model on cuda, fp32 on cpu
        self.model, self.preprocess = clip.load(self.clip_model_name, device=self.device)
        self.model.eval()
        if self.device == "cuda" and not self.fp16:
            self.model.float()
        self.dtype = self.model.visual.conv1.weight.dtype
        with torch.no_grad():
            self.dim = int(self.model.visual.output_dim)
        if self.warmup:
            # Every batch size 1..warmup_max_batch, twice: the first call of a new shape loads CUDA
            # kernels / picks cuBLAS algorithms lazily (tens of ms to seconds), which would otherwise
            # hit the first real request of that size. The model input is always 3x224x224
            # (preprocess), so only the batch dimension varies; cudnn.benchmark is off (default).
            self._in_warmup = True
            t0 = time.monotonic()
            rng = np.random.RandomState(0)
            dummy = [rng.randint(0, 255, (120, 60, 3), dtype=np.uint8)
                     for _ in range(max(self.warmup_max_batch, 1))]
            for n in range(1, len(dummy) + 1):
                for _ in range(2):
                    self._encode(dummy[:n])
            if self.device == "cuda":
                torch.cuda.synchronize()
            self._in_warmup = False
            rospy.loginfo("CLIP warm-up done: batch sizes 1..%d in %.2f s", len(dummy), time.monotonic() - t0)

    def _to_tensor(self, bgr):
        if self.boost_half:                      # v1 BOOST_CLIP behaviour
            h, w = bgr.shape[:2]
            bgr = cv2.resize(bgr, (max(w // 2, 1), max(h // 2, 1)))
        if self.preprocess_mode == "pad":        # keep the whole crop; clip preprocess then
            bgr = core.pad_to_square(bgr, 0)     # only resizes (centre crop is a no-op)
        pil = self._PIL.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        return self.preprocess(pil)

    def _encode(self, crops):
        """list of BGR uint8 crops -> (emb [N, dim] float32 L2-normalised, ok [N] bool)."""
        n = len(crops)
        if n not in self._warmed:
            if self.warmup and not self._in_warmup:
                rospy.logwarn("appearance_worker: first batch of size %d was not covered by the warm-up "
                              "(warmup_max_batch=%d): expect one slow call", n, self.warmup_max_batch)
            self._warmed.add(n)
        batch = torch.stack([self._to_tensor(c) for c in crops]).to(self.device)
        with torch.no_grad():
            feats = self.model.encode_image(batch.to(self.dtype))
        # normalise in float32 on the CPU (helper also flags non-finite/zero rows)
        return core.l2_normalize(feats.float().cpu().numpy())

    # ----------------------------------------------------------------------- callbacks

    def _on_rgb(self, msg):
        key = core.stamp_to_ns(msg.header.stamp.secs, msg.header.stamp.nsecs)
        with self.cond:
            self.rgb_ring.put(key, msg)      # raw message kept; decoded only on request
            self.cond.notify()

    def _on_depth(self, msg):
        key = core.stamp_to_ns(msg.header.stamp.secs, msg.header.stamp.nsecs)
        with self.cond:
            self.depth_ring.put(key, msg)
            self.cond.notify()

    def _on_request(self, msg):
        with self.cond:
            self.n_requests += 1
            self.queue.push((msg, time.monotonic()))   # drops oldest beyond max_pending
            self.cond.notify()

    # --------------------------------------------------------------------------- loop

    def _loop(self):
        while not rospy.is_shutdown():
            with self.cond:
                if len(self.queue) == 0:
                    self.cond.wait(0.1)
                    continue
                pending = self.queue.items()
                ready, no_image, any_wait = [], [], False
                now = time.monotonic()
                for item in pending:
                    msg, t_arr = item
                    st = core.resolve_request(
                        core.stamp_to_ns(msg.header.stamp.secs, msg.header.stamp.nsecs),
                        self.rgb_ring, self.depth_ring, self.use_depth_mask,
                        now - t_arr, self.wait_image_s)
                    if st == "wait":
                        any_wait = True
                        continue
                    self.queue.remove(item)
                    key = core.stamp_to_ns(msg.header.stamp.secs, msg.header.stamp.nsecs)
                    if st == "ready":
                        ready.append((item, self.rgb_ring.get(key),
                                      self.depth_ring.get(key) if self.use_depth_mask else None))
                    else:
                        if st == "no_rgb":
                            self.n_no_rgb += 1
                        else:
                            self.n_no_depth += 1
                        no_image.append(item)
            try:
                for msg, t_arr in no_image:
                    self._publish(msg, [False] * len(msg.det_ids),
                                  [np.zeros(self.dim, np.float32)] * len(msg.det_ids))
                if ready:
                    self._process(ready)
                elif any_wait:
                    time.sleep(0.005)
            except Exception as e:           # never let the worker thread die
                rospy.logerr("appearance_worker: processing failed: %s", e)

    def _decode_cache(self, cache, key, msg, kind):
        k = (kind, key)
        if k not in cache:
            if kind == "rgb":
                cache[k] = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            else:
                cache[k] = core.depth_to_meters(
                    self.bridge.imgmsg_to_cv2(msg, "passthrough"), self.depth_int_scale)
        return cache[k]

    def _process(self, ready):
        cache = {}
        prepared = []          # (msg, t_arr, crops list[ndarray], crop_index list[int])
        for (msg, t_arr), rgb_msg, depth_msg in ready:
            n = len(msg.det_ids)
            key = core.stamp_to_ns(msg.header.stamp.secs, msg.header.stamp.nsecs)
            crops, crop_index = [], [-1] * n
            fields_ok = all(len(a) >= n for a in (msg.box_x, msg.box_y, msg.box_w, msg.box_h))
            if fields_ok:
                rgb = self._decode_cache(cache, key, rgb_msg, "rgb")
                depth = (self._decode_cache(cache, key, depth_msg, "depth")
                         if depth_msg is not None else None)
                for i in range(n):
                    dmin = msg.depth_min[i] if i < len(msg.depth_min) else float("nan")
                    dmax = msg.depth_max[i] if i < len(msg.depth_max) else float("nan")
                    crop, _ = core.prepare_crop(
                        rgb, (msg.box_x[i], msg.box_y[i], msg.box_w[i], msg.box_h[i]),
                        dmin, dmax, depth, self.min_box_w, self.min_box_h, self.min_fg_frac)
                    if crop is not None:
                        crop_index[i] = len(crops)
                        crops.append(crop)
            prepared.append((msg, t_arr, crops, crop_index))

        batches = core.make_batches([len(p[2]) for p in prepared], self.max_batch)
        in_batch = set(i for b in batches for i in b)
        # requests without any valid crop are answered immediately (all invalid)
        for i, (msg, t_arr, crops, crop_index) in enumerate(prepared):
            if i not in in_batch:
                self._publish(msg, [False] * len(msg.det_ids),
                              [np.zeros(self.dim, np.float32)] * len(msg.det_ids))
                self.n_crops_invalid += len(msg.det_ids)
                self.n_crops += len(msg.det_ids)
        for b in batches:
            t0 = time.monotonic()
            all_crops = [c for i in b for c in prepared[i][2]]
            emb, ok = self._encode(all_crops)
            clip_ms = (time.monotonic() - t0) * 1000.0
            off, lat_wall, lat_stamp = 0, 0.0, 0.0
            for i in b:
                msg, t_arr, crops, crop_index = prepared[i]
                idx = [(r + off if r >= 0 else -1) for r in crop_index]
                valid, embs = core.assemble_result(len(msg.det_ids), idx, emb, ok, self.dim)
                off += len(crops)
                self._publish(msg, valid, embs)
                self.n_crops += len(valid)
                self.n_crops_invalid += valid.count(False)
                lat_wall = max(lat_wall, (time.monotonic() - t_arr) * 1000.0)
                lat_stamp = max(lat_stamp,
                                (rospy.Time.now() - msg.header.stamp).to_sec() * 1000.0)
            self._publish_stats(len(all_crops), len(b), clip_ms, lat_wall, lat_stamp)

    def _publish(self, req, valid, embs):
        res = AppearanceResult()
        res.header = req.header
        res.det_ids = list(req.det_ids)
        res.valid = list(valid)
        res.embeddings = []
        for e in embs:
            m = Float32MultiArray()
            m.data = e.tolist()
            res.embeddings.append(m)
        self.result_pub.publish(res)

    def _publish_stats(self, n_crops, n_req, clip_ms, lat_wall, lat_stamp):
        vals = [n_crops, n_req, clip_ms, lat_wall, lat_stamp, self.n_requests, self.queue.dropped,
                self.n_no_rgb, self.n_no_depth, self.n_crops, self.n_crops_invalid]
        self.stats_pub.publish(Float32MultiArray(data=[float(v) for v in vals]))
        rospy.loginfo_throttle(
            5.0, "appearance: batch=%d crops/%d req clip=%.1f ms latency(wall)=%.1f ms "
                 "dropped=%d no_rgb=%d no_depth=%d invalid=%d/%d",
            n_crops, n_req, clip_ms, lat_wall, self.queue.dropped, self.n_no_rgb,
            self.n_no_depth, self.n_crops_invalid, self.n_crops)


def main():
    rospy.init_node("appearance_worker")
    AppearanceWorker()
    rospy.spin()


if __name__ == "__main__":
    main()
