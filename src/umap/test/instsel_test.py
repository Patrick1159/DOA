"""Unit tests of scripts/instsel.py (numpy only): python3 test/instsel_test.py"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
import instsel as IS  # noqa: E402


class T(unittest.TestCase):
    def test_predict(self):
        x = np.array([1., 2., 3., 0.5, -1., 0.])
        P = np.diag([0.01, 0.02, 0.03, 0.1, 0.2, 0.3])
        xh, Ph = IS.predict(x, P, 0.1)
        np.testing.assert_allclose(xh, [1.05, 1.9, 3.0, 0.5, -1., 0.])
        # P_pos + dt^2 P_vv on the diagonal for a block-diagonal P: 0.01 + 0.01*0.1 = 0.011
        np.testing.assert_allclose(np.diag(Ph)[:3], [0.011, 0.022, 0.033])
        np.testing.assert_allclose(np.diag(Ph)[3:], [0.1, 0.2, 0.3])

    def test_R(self):
        np.testing.assert_allclose(IS.meas_R(2.0, True, .05, .01, .03, .01), 0.1 * np.eye(3))
        R = IS.meas_R(2.0, False, .05, .01, .03, .01)
        # sl = 0.05, sd = 0.05 + 0.01*4 = 0.09
        np.testing.assert_allclose(np.diag(R), [0.0025, 0.0025, 0.0081])

    def test_gate(self):
        xh = np.zeros(6); Ph = np.zeros((6, 6))
        R = np.diag([0.01, 0.04, 0.09])
        # nu = (0.1, 0.2, 0.3) -> d2 = 1 + 1 + 1 = 3
        self.assertAlmostEqual(IS.gate_d2([0.1, 0.2, 0.3], xh, Ph, R), 3.0)

    def test_predict_tracks_age(self):
        P = np.eye(6) * 0.01
        tr = {1: (10.0, np.zeros(6), P), 2: (9.0, np.zeros(6), P), 3: (10.1, np.zeros(6), P)}
        p = IS.predict_tracks(tr, 10.2)
        self.assertEqual(sorted(p), [1, 3])           # id 2 is 1.2 s old: absent; id 3 is 0.1 s old
        self.assertAlmostEqual(p[1][2], 0.2)

    def test_gallery(self):
        g = IS.Gallery(k=3)
        e = lambda i: np.eye(32, dtype=np.float32)[i] * 2.0
        g.update([(1, e(0)), (2, e(1))])
        g.update([(1, e(0)), (2, e(2))])               # same descriptor of id 1 is not added again
        self.assertEqual(len(g.get(1)), 1)
        self.assertEqual(len(g.get(2)), 2)
        g.update([(1, np.array([1., 1., 1.]))])        # placeholder ignored; id 2 left the feedback -> dropped
        self.assertEqual(len(g.get(1)), 1)
        self.assertEqual(g.get(2), [])
        for i in range(5):
            g.update([(1, e(i))])
        self.assertEqual(len(g.get(1)), 3)             # ring buffer of K = 3
        np.testing.assert_allclose(np.linalg.norm(g.get(1)[0]), 1.0, atol=1e-6)

    def test_select_person_vs_pillar(self):
        # one track at (0, 0, 2.0) with identity-ish P; person and a static pillar next to it, both inside the gate.
        P = np.diag([0.01, 0.01, 0.01, 0.1, 0.1, 0.1])
        tr = {7: (5.0, np.array([0., 0., 2.0, 0., 0., 0.]), P)}
        preds = IS.predict_tracks(tr, 5.033)
        rfn = lambda z: IS.meas_R(z, False, .05, .01, .03, .01)
        zj = np.array([0.05, 0.0, 2.0])
        cand = IS.candidate_tracks(zj, 2.0, preds, rfn)
        self.assertEqual(cand, [7])
        person = np.array([0.0, 0.0, 2.05]); pillar = np.array([0.2, 0.0, 2.0]); far = np.array([3.0, 0.0, 2.0])
        t_person = [IS.instance_tracks(m, cand, preds, rfn) for m in (person, pillar, far)]
        self.assertEqual(t_person[0], [7]); self.assertEqual(t_person[2], [])   # far instance is outside the gate
        gal = IS.Gallery(); fp = np.zeros(32, np.float32); fp[0] = 1.0; fq = np.zeros(32, np.float32); fq[1] = 1.0
        gal.update([(7, fp)])
        s_person = IS.score_instance(fp * 0.9 + 0.1 * fq, t_person[0], gal)
        s_pillar = IS.score_instance(fq, t_person[1], gal)
        self.assertTrue(s_person[0] > s_pillar[0])
        self.assertEqual(s_person[1], 7)
        self.assertEqual(IS.choose([s_pillar, s_person, None]), 1)
        self.assertEqual(IS.choose([None, (float('nan'), None)]), None)

    def test_pillar_in_gate_wins_only_if_closer_in_appearance(self):
        gal = IS.Gallery(); f = np.zeros(32, np.float32); f[3] = 1.0; gal.update([(1, f)])
        a = IS.score_instance(f, [1], gal); b = IS.score_instance(-f, [1], gal)
        self.assertAlmostEqual(a[0], 1.0, places=6); self.assertAlmostEqual(b[0], -1.0, places=6)
        self.assertEqual(IS.choose([b, a]), 1)


if __name__ == '__main__':
    unittest.main()
