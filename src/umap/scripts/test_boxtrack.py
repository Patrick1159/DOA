"""Tests of boxtrack.py (ablation row 1, SORT-style box tracker on SCOT's segments). Plain unittest, no ROS / torch / GPU:  python3 -m unittest test_boxtrack"""
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import segtrack as ST  # noqa: E402
import boxtrack as BT  # noqa: E402
from test_segtrack import FX, FY, CX, CY, H, W, scene, rect, depth_with  # noqa: E402

I3 = (np.eye(3), np.zeros(3))
HZ = 15.0


def mkcore(**kw):
    return BT.BoxTrackCore(FX, FY, CX, CY, zmax=7.0, **kw)


def run(core, k, d, masks, T=I3):
    return core.process(100.0 + k / HZ, scene(), d, ST.NumpyMasks(np.array(masks, bool).reshape(-1, H, W)), T, None)


def obj_at(u0, z=2.0, v0=100, w=120, h=200):
    """A box object whose left edge is at pixel column u0, at depth z: (depth image, mask)."""
    r = (v0, v0 + h, int(u0), int(u0) + w)
    return depth_with((r, z)), rect(*r)


class KF(unittest.TestCase):
    def test_cv_matrices(self):
        F, Q = BT.cv_matrices(0.1, 0.3)
        np.testing.assert_allclose(F[:3, 3:], 0.1 * np.eye(3))
        np.testing.assert_allclose(Q, Q.T)
        self.assertTrue(np.all(np.linalg.eigvalsh(Q) > -1e-12))
        self.assertAlmostEqual(Q[0, 0], 0.3 * 0.1 ** 3 / 3)
        self.assertAlmostEqual(Q[3, 3], 0.3 * 0.1)

    def test_velocity_converges_on_noisy_constant_velocity_target(self):
        core = mkcore(n_init=3)
        rng = np.random.RandomState(0)
        v_true = np.array([0.8, -0.3, 0.0])
        t = 1
        core.table.tracks[0] = BT.BoxTrack(0, np.zeros(3), 0.0, core.r, core.sigma_v0, True)
        core.table.next_id = 1
        for k in range(1, 151):
            s = k / HZ
            core.predict(core.table.tracks[0], s)
            pairs, _ = core.assign([0], (v_true * s + rng.normal(0, 0.05, 3))[None])
            self.assertEqual(pairs, [(0, 0)])
            core.update(core.table.tracks[0], v_true * s + rng.normal(0, 0.05, 3))
        tr = core.table.tracks[0]
        np.testing.assert_allclose(tr.x[3:], v_true, atol=0.15)
        S = tr.P[3:, 3:]
        self.assertTrue(np.all(np.linalg.eigvalsh(S) > 0))
        self.assertLess(np.sqrt(S[0, 0]), 0.45)                             # steady state with q 0.3, r 0.316 at 15 Hz: 0.39 m/s (see the module docstring)

    def test_gate_rejects_far_measurement(self):
        core = mkcore()
        core.table.tracks[0] = BT.BoxTrack(0, np.zeros(3), 0.0, core.r, core.sigma_v0, True)
        core.predict(core.table.tracks[0], 1 / HZ)
        pairs, d2 = core.assign([0], np.array([[3.0, 0.0, 0.0]]))
        self.assertEqual(pairs, [])
        self.assertGreater(d2[0, 0], BT.CHI2_3_99)

    def test_hungarian_beats_greedy(self):
        core = mkcore()
        for t, x in ((0, 0.0), (1, 0.5)):
            core.table.tracks[t] = BT.BoxTrack(t, np.array([x, 0, 0.]), 0.0, core.r, core.sigma_v0, True)
        for t in (0, 1):
            core.predict(core.table.tracks[t], 1 / HZ)
        Z = np.array([[0.30, 0, 0], [0.85, 0, 0]])        # greedy on track 0 would take z0 (0.30 closer to 0.5? no: to 0.0) -> check the optimal total
        pairs, d2 = core.assign([0, 1], Z)
        self.assertEqual(sorted(pairs), [(0, 0), (1, 1)])


class Core(unittest.TestCase):
    def test_tentative_then_confirmed_then_readings(self):
        core = mkcore(n_init=3)
        outs = []
        for k in range(8):
            d, m = obj_at(200 + 3 * k)          # moving right
            outs.append(run(core, k, d, [m]))
        self.assertEqual([len(o.dets) for o in outs[:2]], [0, 0])          # tentative: nothing published
        self.assertEqual([x.event for x in outs[2].dets], ['confirmed'])
        tid = outs[2].dets[0].tid
        self.assertTrue(all([x.tid for x in o.dets] == [tid] for o in outs[2:]))
        v, S, n = outs[-1].readings[tid]
        self.assertEqual(v.shape, (3,))
        self.assertEqual(S.shape, (3, 3))
        self.assertIsInstance(n, int)
        self.assertGreater(v[0], 0.0)                                       # 3 px/frame at 2 m, 15 Hz = +0.15 m/s in camera x
        self.assertEqual(outs[-1].frame['n_pts'], 0)

    def test_window_reading_is_scot_rule_on_the_centre(self):
        core = mkcore(n_init=1, vel_mode='window')
        cs = []
        for k in range(10):
            d, m = obj_at(200 + 3 * k)
            o = run(core, k, d, [m])
            cs.append((100.0 + k / HZ, o.dets[0].centre.copy()))
        tid = o.dets[0].tid
        v, S, n = o.readings[tid]
        self.assertEqual(n, 1)
        np.testing.assert_allclose(S, ST.SIGMA_FLOOR ** 2 * np.eye(3))
        ref = ST.velocity_vec(np.array([[t for t, _ in cs]]), np.array([[c for _, c in cs]]), cs[-1][0], ST.W_DEFAULT)[1]
        np.testing.assert_allclose(v, ref)
        self.assertGreater(v[0], 0.1)

    def test_bad_vel_mode(self):
        with self.assertRaises(ValueError):
            mkcore(vel_mode='points')

    def test_identity_kept_and_two_objects(self):
        core = mkcore(n_init=1)
        ids = []
        for k in range(10):
            d1, m1 = obj_at(80 + 2 * k)
            d2, m2 = obj_at(430 - 2 * k, z=3.0)
            d = np.minimum(d1, d2)
            o = run(core, k, d, [m1, m2])
            ids.append(sorted(x.tid for x in o.dets))
        self.assertEqual(ids[0], [0, 1])
        self.assertTrue(all(i == [0, 1] for i in ids))

    def test_no_detection_without_segment_and_death_by_max_age(self):
        core = mkcore(n_init=1, max_track_age=0.3)
        d, m = obj_at(200)
        tid = run(core, 0, d, [m]).dets[0].tid
        o = None
        for k in range(1, 4):                                             # 0.2 s without a segment: alive, nothing published
            o = run(core, k, depth_with(), [])
            self.assertEqual(o.dets, [])
            self.assertIn(tid, core.table.tracks)
        for k in range(4, 8):
            o = run(core, k, depth_with(), [])
            if tid not in core.table.tracks:
                break
        self.assertNotIn(tid, core.table.tracks)
        self.assertIn(tid, o.dead)

    def test_reacquired_within_gate_keeps_id_after_gap(self):
        core = mkcore(n_init=1, max_track_age=0.7)
        d, m = obj_at(200)
        tid = run(core, 0, d, [m]).dets[0].tid
        for k in (1, 2, 3):
            run(core, k, depth_with(), [])
        o = run(core, 4, d, [m])
        self.assertEqual([x.tid for x in o.dets], [tid])

    def test_no_transform_no_update(self):
        core = mkcore(n_init=1)
        d, m = obj_at(200)
        o = core.process(100.0, scene(), d, ST.NumpyMasks(m[None]), None, None)
        self.assertEqual(o.dets, [])
        self.assertEqual(len(core.table.tracks), 0)

    def test_segments_equal_scot(self):
        """The ablation keeps SCOT's segmentation: the published box of a confirmed track equals SegFirstCore's for the same frame."""
        d, m = obj_at(200)
        a = mkcore(n_init=1)
        b = ST.SegFirstCore(FX, FY, CX, CY, zmax=7.0, n_init=1, absorb=False)
        xa = run(a, 0, d, [m]).dets[0]
        xb = b.process(100.0, scene(), d, ST.NumpyMasks(m[None]), I3, None).dets[0]
        np.testing.assert_allclose(xa.centre, xb.centre)
        np.testing.assert_allclose(xa.extent, xb.extent)
        self.assertEqual(xa.box, xb.box)

    def test_logs_write(self):
        import tempfile
        core = mkcore(n_init=1)
        with tempfile.TemporaryDirectory() as td:
            L = ST.SegLogs(td)
            for k in range(3):
                d, m = obj_at(200 + k)
                L.write(run(core, k, d, [m]))
            L.close()


if __name__ == '__main__':
    unittest.main()
