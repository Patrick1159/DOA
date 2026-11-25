"""Tests of the 2026-11-25 masktrack_node perf edits: vectorised depth lifting (bit-exact against the loop), the FastSAM stage-1 cache (SamPipeline) and the threaded
pipeline end to end. Plain unittest, no ROS / torch / GPU: python3 -m unittest test_masktrack_perf   (the node tests reuse the stubs of test_masktrack_diag)."""
import os
import sys
import tempfile
import threading
import time
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import instsel as IS  # noqa: E402

CAM = (320.0, 240.0, 605.3289, 604.1)          # cx, cy, fx, fy


def loop_lift(d, uv):
    return np.array([IS.lift_at(d, u, v, *CAM) for u, v in uv]).reshape(-1, 3)


class LiftPoints(unittest.TestCase):
    def _case(self, seed, dtype, uvtype, H=60, W=80, n=600):
        rng = np.random.RandomState(seed)
        d = rng.uniform(0, 7.5, (H, W)).astype(dtype)
        d[rng.rand(H, W) < 0.25] = 0.0                       # invalid
        d[rng.rand(H, W) < 0.02] = np.nan
        d[rng.rand(H, W) < 0.02] = np.inf
        uv = np.concatenate([rng.uniform(-3, W + 3, (n, 2)),
                             np.array([[10.5, 20.5], [11.5, 3.5], [0.5, 0.5], [W - 1.5, H - 1.5], [W - 2.4, H - 2.4], [1.0, 1.0], [W - 2.0, H - 2.0]])]).astype(uvtype)
        ref, got = loop_lift(d, uv), IS.lift_points(d, uv, *CAM)
        self.assertEqual(got.dtype, np.float64)
        self.assertTrue(np.array_equal(ref, got, equal_nan=True), (seed, dtype, uvtype))
        self.assertEqual(ref.tobytes(), got.tobytes())       # bit-exact, NaN pattern included
        self.assertGreater(np.isfinite(ref[:, 2]).sum(), 50)

    def test_float32_depth_float32_points(self):          # the node: depth float32, cv2 points float32
        for seed in range(8):
            self._case(seed, np.float32, np.float32)

    def test_float64_depth_and_points(self):
        for seed in range(4):
            self._case(100 + seed, np.float64, np.float64)

    def test_mixed(self):
        self._case(7, np.float32, np.float64)
        self._case(8, np.float64, np.float32)

    def test_empty_and_all_outside(self):
        d = np.full((20, 20), 2.0, np.float32)
        self.assertEqual(IS.lift_points(d, np.zeros((0, 2), np.float32), *CAM).shape, (0, 3))
        out = IS.lift_points(d, np.array([[0.2, 5.0], [50.0, 5.0]], np.float32), *CAM)
        self.assertTrue(np.isnan(out).all())

    def test_constant_depth_exact_values(self):
        d = np.full((20, 20), 2.5, np.float32)
        out = IS.lift_points(d, np.array([[10.0, 10.0]], np.float32), *CAM)
        self.assertEqual(out[0, 2], 2.5)
        self.assertEqual(out.tobytes(), loop_lift(d, np.array([[10.0, 10.0]], np.float32)).tobytes())


class SamCache(unittest.TestCase):
    def test_hit_miss_and_removal(self):
        sp = IS.SamPipeline(cap=3)
        sp.offer(1.0, 'img1')
        self.assertEqual(sp.take(), (1.0, 'img1'))
        self.assertEqual(sp.claim(1.0), ('wait', None))               # in flight: the worker waits, no duplicate run
        sp.finish(1.0, ('res1', 12.0))
        self.assertEqual(sp.claim(1.0), ('hit', ('res1', 12.0)))
        self.assertEqual(sp.claim(1.0), ('miss', None))               # used once (removed)
        self.assertEqual(sp.claim(9.0), ('miss', None))
        self.assertEqual((sp.n_run, sp.n_hit, sp.n_miss), (1, 1, 2))

    def test_eviction_keeps_last_cap(self):
        sp = IS.SamPipeline(cap=3)
        for k in range(1, 6):
            sp.offer(float(k), k)
            sp.take()
            sp.finish(float(k), 'r%d' % k)
        self.assertEqual(list(sp.cache), [3.0, 4.0, 5.0])
        self.assertEqual(sp.claim(2.0)[0], 'miss')
        self.assertEqual(sp.claim(3.0), ('hit', 'r3'))
        self.assertEqual(sp.n_evicted, 2)

    def test_one_pending_frame_newest_wins(self):
        sp = IS.SamPipeline()
        for k in (1.0, 2.0, 3.0):
            sp.offer(k, k)
        self.assertEqual(sp.take(), (3.0, 3.0))                      # the older two were never started
        self.assertIsNone(sp.take())
        self.assertEqual(sp.n_replaced, 2)

    def test_stale_frame_skipped_and_old_results_dropped(self):
        sp = IS.SamPipeline()
        sp.offer(1.0, 1)
        sp.take()
        sp.finish(1.0, 'r1')
        sp.offer(2.0, 2)
        sp.mark_done(2.0)                                            # the worker is already at 2.0 (e.g. it ran FastSAM itself)
        self.assertIsNone(sp.take())
        self.assertEqual(sp.n_skipped, 1)
        self.assertEqual(sp.claim(1.0)[0], 'miss')                   # older result dropped

    def test_claim_withdraws_pending_of_same_stamp(self):
        sp = IS.SamPipeline()
        sp.offer(5.0, 5)
        self.assertEqual(sp.claim(5.0), ('miss', None))
        self.assertIsNone(sp.take())                                 # stage 1 must not run it too

    def test_follow_pending_of_worker_stamp_is_run_by_stage1(self):
        sp = IS.SamPipeline(follow=True)
        sp.offer(5.0, 5)
        sp.mark_done(5.0)                                            # the worker won the race for the frame
        self.assertEqual(sp.claim(5.0), ('wait', None))              # not withdrawn
        self.assertEqual(sp.take(), (5.0, 5))                        # stage 1 still takes it
        self.assertEqual(sp.claim(5.0), ('wait', None))
        sp.finish(5.0, 'r5')
        self.assertEqual(sp.claim(5.0), ('hit', 'r5'))
        sp.offer(6.0, 6)
        sp.mark_done(7.0)
        self.assertIsNone(sp.take())                                 # an older frame is still skipped
        self.assertEqual(sp.n_skipped, 1)

    def test_failed_stage1_is_a_miss(self):
        sp = IS.SamPipeline()
        sp.offer(1.0, 1)
        sp.take()
        sp.finish(1.0, None)
        self.assertEqual(sp.claim(1.0), ('miss', None))
        self.assertEqual(sp.n_run, 0)


class PickFrame(unittest.TestCase):
    """segfirst worker frame choice: the consumer follows stage 1 (IS.pick_frame)."""

    def test_inflight_chosen_newer_kept(self):
        k, shed = IS.pick_frame([1.0, 2.0, 3.0, 4.0], 2.0, 0.5)
        self.assertEqual((k, shed), (1, [0]))            # 3.0 and 4.0 stay queued

    def test_inflight_is_oldest_nothing_shed(self):
        self.assertEqual(IS.pick_frame([1.0, 2.0], 1.0, 0.0), (0, []))

    def test_newest_when_idle(self):
        self.assertEqual(IS.pick_frame([1.0, 2.0, 3.0], None, 0.0), (2, [0, 1]))

    def test_single_frame(self):
        self.assertEqual(IS.pick_frame([5.0], None, 1.0), (0, []))
        self.assertEqual(IS.pick_frame([5.0], 5.0, 1.0), (0, []))

    def test_stale_inflight_ignored(self):
        self.assertEqual(IS.pick_frame([3.0, 4.0], 2.0, 3.5), (1, [0]))     # inflight 2.0 <= done 3.5 and not queued
        self.assertEqual(IS.pick_frame([3.0, 4.0], 3.0, 3.0), (1, [0]))     # inflight == done: not newer

    def test_inflight_not_queued(self):
        self.assertEqual(IS.pick_frame([3.0, 4.0], 3.5, 1.0), (1, [0]))     # frame no longer in the deque -> newest

    def test_sequence_never_loses_the_inflight_frame(self):
        # stage 1 is always one frame ahead of what the worker has taken; the worker takes frames in order with no shed while it keeps up
        sp = IS.SamPipeline()
        q = [1.0, 2.0, 3.0]
        sp.inflight = 1.0
        k, shed = IS.pick_frame(q, sp.inflight, sp.done)
        sp.mark_done(q[k])
        del q[:k + 1]
        self.assertEqual((k, shed, q), (0, [], [2.0, 3.0]))
        sp.inflight = 2.0
        k, shed = IS.pick_frame(q, sp.inflight, sp.done)
        self.assertEqual((k, shed), (0, []))


class Pipelined(unittest.TestCase):
    """Threaded node: sam_pipeline on gives the same published messages and masktrack.csv rows as off, never calls the model from two threads at once, and
    uses the cache."""

    class SlowModel:
        def __init__(self):
            self.lock = threading.Lock()
            self.active = 0
            self.max_active = 0
            self.calls = 0

        def __call__(self, img, **kw):
            with self.lock:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
                self.calls += 1
            time.sleep(0.004)
            with self.lock:
                self.active -= 1
            import types
            return [types.SimpleNamespace(masks=object())]

    def run_node(self, pipeline, frames, T):
        with tempfile.TemporaryDirectory() as ld:
            n = T.make_node(ld, shed=False, sam_pipeline=pipeline)
            n.model = Pipelined.SlowModel()
            for t, img, d16, m in frames:
                n._frame_cb(T.Msg(img, t), T.Msg(d16, t))
                time.sleep(0.008)
                n._obs_cb(m)
                time.sleep(0.004)
            t0 = time.time()
            while len(n.pub.msgs) < len(frames) and time.time() - t0 < 30:
                time.sleep(0.02)
            self.assertEqual(len(n.pub.msgs), len(frames))
            rows = T.rows_of(n, ld)
            return n, [T.key(m) for m in n.pub.msgs], rows

    def test_same_outputs_pipeline_on_off(self):
        import test_masktrack_diag as T
        frames = T.stream(40)
        off, pub_off, rows_off = self.run_node(False, frames, T)
        on, pub_on, rows_on = self.run_node(True, frames, T)
        self.assertEqual(pub_on, pub_off)
        self.assertEqual(rows_on, rows_off)
        self.assertEqual(on.model.max_active, 1)                      # one model call at a time (model lock)
        self.assertGreater(on.sp.n_hit, 0)
        self.assertEqual(on.sp.n_hit + on.sp.n_miss, off.model.calls)  # every FastSAM need of the worker was a hit or a (counted) own run
        self.assertEqual(on.model.calls, on.sp.n_run + on.sp.n_miss)
        self.assertGreater(sum(sum(k[4]) for k in pub_on), 0)


if __name__ == '__main__':
    unittest.main()
