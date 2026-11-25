"""Tests T0-T11 of segtrack.py (impl_plan.md section 4, S1). Plain unittest, no ROS / torch / GPU:  python3 -m unittest test_segtrack
Needs numpy, scipy, opencv. T0 and T8 import masktrack_node through the stubs of test_masktrack_diag (rospy, torch, ... replaced)."""
import os
import sys
import unittest

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_masktrack_diag as TD  # noqa: E402  (installs the stubs, imports masktrack_node as TD.MT)
import segtrack as ST  # noqa: E402

MT = TD.MT
FX = FY = 605.0
CX, CY = 320.0, 240.0
H, W = 480, 640


class T0Constants(unittest.TestCase):
    def test_constants_equal_masktrack(self):
        for n in ('MIN_MASK_VALID_PX', 'DEPTH_MARGIN', 'ZMIN', 'ERODE_K', 'N_MIN', 'N_TARGET', 'FX_REF', 'ERODE_IT_REF', 'MIN_DIST_REF', 'FB_THRESH', 'WIN',
                  'LEVELS', 'W_DEFAULT', 'SPAN_FRAC', 'N_PUB_MIN', 'SIGMA_FLOOR', 'MAD_SCALE', 'KEEP_NO_MASK_S'):
            self.assertEqual(getattr(ST, n), getattr(MT, n), n)


class T1T2Associate(unittest.TestCase):
    def test_t1_claim(self):
        votes = np.array([[10, 0], [1, 8]])
        A = ST.associate(votes, [5, 7], np.array([2.0, 3.0]), np.array([0.4, 0.4]))
        self.assertEqual(A.primary, {5: 0, 7: 1})
        self.assertEqual(A.births, [])
        self.assertFalse(A.merges)

    def test_t2_birth_below_vmin(self):
        votes = np.array([[2, 1], [0, 0]])
        A = ST.associate(votes, [5, 7], np.array([2.0, 3.0]), np.array([0.4, 0.4]))
        self.assertEqual(A.births, [0, 1])
        self.assertEqual(A.primary, {})
        A = ST.associate(np.zeros((2, 0), int), [], np.array([2.0, 3.0]), np.array([0.4, 0.4]))     # no track at all
        self.assertEqual(A.births, [0, 1])

    def test_split_rules_and_merge_at_associate_level(self):
        votes = np.array([[20, 0, 0, 0], [6, 0, 0, 0], [5, 0, 0, 0], [0, 9, 0, 0], [0, 0, 4, 4], [0, 0, 7, 0], [0, 0, 0, 0]])
        # track 5 claims masks 0,1,2; mask 3 is track 7's; mask 4 merges tracks 9 and 11; mask 5 is track 9's (claimant merge-involved); mask 6 is a birth
        z = np.array([2.0, 2.1, 3.5, 4.0, 2.0, 2.0, 6.0])
        A = ST.associate(votes, [5, 7, 9, 11], z, np.full(7, 0.4))
        self.assertEqual(A.primary, {5: 0, 7: 3})
        self.assertEqual(A.unions[5], [1])                      # inside 2.0 +- 0.2 +- 0.3
        self.assertEqual(A.split_births, [(2, 5)])              # 3.5 is outside
        self.assertEqual(A.merges, {4: [9, 11]})
        self.assertEqual(A.nomask, {9, 11})
        self.assertEqual(A.ignored, [5])                        # claimant is merge-involved: literal reading of plan 3.1
        self.assertEqual(A.births, [6])


class T3TrackTable(unittest.TestCase):
    def test_nomask_points_offset_then_death_no_reuse(self):
        tb = ST.TrackTable()
        t = tb.birth(10.0)
        c, e = np.array([1.0, 0.2, 3.0]), np.array([0.5, 1.7, 0.4])
        med = np.array([1.1, 0.0, 2.9])
        tb.set_mask_reading(t, c, e, med)
        pm = np.array([1.5, 0.1, 3.2])
        cc, ee = tb.detect_without_mask(t, 10, pm)
        np.testing.assert_allclose(cc, pm + (c - med))
        np.testing.assert_allclose(ee, e)
        self.assertIsNone(tb.detect_without_mask(t, 9, pm))
        tb.mark_detection(t, 10.5)
        self.assertEqual(tb.reap(11.2, 0.7), [])                # 0.7 s exactly: not yet
        self.assertEqual(tb.reap(11.21, 0.7), [t])
        self.assertNotIn(t, tb.tracks)
        self.assertEqual(tb.birth(12.0), t + 1)                 # id never reused


# ---------------------------------------------------------------------------------------------- synthetic scenes for the core
def scene(seed=0):
    rng = np.random.RandomState(seed)
    tex = cv2.normalize(cv2.GaussianBlur(rng.randint(0, 255, (H, W)).astype(np.float32), (0, 0), 1.5), None, 20, 235, cv2.NORM_MINMAX).astype(np.uint8)
    return tex


def rect(y0, y1, x0, x1):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


def depth_with(*rects_z, bg=5.0):
    d = np.full((H, W), bg, np.float32)
    for (y0, y1, x0, x1), z in rects_z:
        d[y0:y1, x0:x1] = z
    return d


def mkcore(**kw):
    kw.setdefault('n_init', 1)          # the tests below predate F1 / F2 (plan section 14): pre-F1 behaviour unless a test asks for n_init=3 / absorb=True
    kw.setdefault('absorb', False)
    return ST.SegFirstCore(FX, FY, CX, CY, zmax=7.0, **kw)


def run(core, k, gray, d, masks, hz=15.0):
    return core.process(100.0 + k / hz, gray, d, ST.NumpyMasks(np.array(masks, bool).reshape(-1, H, W)), (np.eye(3), np.zeros(3)), None)


OBJ = (100, 300, 200, 320)      # y0, y1, x0, x1 ; 120 px wide, 200 px tall at 2 m = 0.40 m x 0.66 m


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.g = scene()

    def test_birth_then_claim_then_union(self):                       # T1 at core level, T4 split inside the band
        core = mkcore()
        d = depth_with((OBJ, 2.0))
        full = rect(*OBJ)
        o = run(core, 0, self.g, d, [full])
        self.assertEqual([x.event for x in o.dets], ['birth'])
        self.assertGreater(len(core.ps), 20)
        tid = o.dets[0].tid
        o = run(core, 1, self.g, d, [full])
        self.assertEqual([(x.tid, x.event) for x in o.dets], [(tid, 'claim')])
        top, bot = rect(100, 220, 200, 320), rect(220, 300, 200, 320)       # over-segmented object, same depth
        o = run(core, 2, self.g, d, [top, bot])
        self.assertEqual(len(o.dets), 1)
        x = o.dets[0]
        self.assertEqual((x.tid, x.event, sorted(x.masks)), (tid, 'union', [0, 1]))
        ref = run(mkcore(), 0, self.g, d, [full]).dets[0]
        np.testing.assert_allclose(x.extent, ref.extent, atol=0.02)         # union extent = the whole object's extent
        np.testing.assert_allclose(x.centre, ref.centre, atol=0.02)

    def test_t5_split_outside_band_births_and_relabels(self):
        core = mkcore()
        d = depth_with((OBJ, 2.0))
        o = run(core, 0, self.g, d, [rect(*OBJ)])
        tid = o.dets[0].tid
        d2 = d.copy()
        d2[220:300, 200:320] = 3.5                                          # the lower part is now another object far behind
        top, bot = rect(100, 220, 200, 320), rect(220, 300, 200, 320)
        n_before = int((core.ps.tid == tid).sum())
        v_in_bot = int(((core.ps.pts[:, 1] >= 220) & (core.ps.tid == tid)).sum())
        o = run(core, 1, self.g, d2, [top, bot])
        evs = {x.tid: x.event for x in o.dets}
        self.assertEqual(evs[tid], 'claim')
        new = [t for t, e in evs.items() if e == 'split_birth']
        self.assertEqual(len(new), 1)
        self.assertGreater(new[0], tid)
        self.assertGreater(v_in_bot, 3)
        self.assertGreater(int((core.ps.tid == new[0]).sum()), 0)           # points inside the lower mask relabelled to the new id
        pts_new, pts_old = core.ps.pts[core.ps.tid == new[0]], core.ps.pts[core.ps.tid == tid]
        self.assertTrue((pts_new[:, 1] >= 219.5).all())                     # the new track owns only points of the lower mask
        self.assertTrue((pts_old[:, 1] < 220.5).all())                      # the parent keeps the upper ones

    def test_t6_merge_no_mask_labels_unchanged_no_seeds(self):
        core = mkcore()
        A_, B_ = (100, 300, 200, 300), (100, 300, 330, 430)
        d = depth_with((A_, 2.0), (B_, 2.0), bg=2.3)       # background near: the merged mask must not be dropped by the 2 m size rule
        o = run(core, 0, self.g, d, [rect(*A_), rect(*B_)])
        ids = sorted(x.tid for x in o.dets)
        self.assertEqual(len(ids), 2)
        run(core, 1, self.g, d, [rect(*A_), rect(*B_)])
        tid_before, n_before = core.ps.tid.copy(), len(core.ps)
        merged = rect(100, 300, 200, 430)
        o = run(core, 2, self.g, d, [merged])
        self.assertEqual(sorted(core.table.tracks), ids)                    # no new track
        np.testing.assert_array_equal(np.sort(core.ps.tid), np.sort(tid_before))   # labels unchanged
        self.assertEqual(len(core.ps), n_before)                            # no seeds
        self.assertEqual(o.frame['n_seeded'], 0)
        self.assertEqual(o.frame['n_merge_masks'], 1)
        self.assertEqual(sorted((x.tid, x.has_mask, x.centre_src) for x in o.dets), [(ids[0], False, 'points'), (ids[1], False, 'points')])
        self.assertEqual({r['tid']: r['event'] for r in o.rows}, {ids[0]: 'merge', ids[1]: 'merge'})
        for t in ids:                                                       # both measured from their points: still read
            self.assertTrue(((core.ps.tid == t).sum()) >= 10)

    def test_t3_t7_maskless_then_points_dropped_then_dead(self):
        core = mkcore()
        d = depth_with((OBJ, 2.0))
        o = run(core, 0, self.g, d, [rect(*OBJ)])
        tid = o.dets[0].tid
        died = None
        for k in range(1, 30):
            o = run(core, k, self.g, d, [])
            if 1 <= k <= 7:                                                 # stamp - last_own <= 0.5: points kept, detection from points + offset
                self.assertEqual([x.centre_src for x in o.dets], ['points'], k)
                self.assertGreaterEqual(o.dets[0].n_pts, 10)
            if k == 8:                                                      # 0.533 s outside any own mask: points dropped
                self.assertEqual(len(core.ps), 0)
                self.assertEqual(o.dets, [])
            if tid in o.dead and died is None:
                died = k
        self.assertEqual(died, 18)                                          # last detection k=7 (0.467 s), dead when age > 0.7 s: k=18 (1.2 s)
        o = run(core, 30, self.g, d, [rect(*OBJ)])
        self.assertGreater(o.dets[0].tid, tid)                              # id never reused

    def test_t9_floor_only_mask_removed_by_plane(self):
        up, hc = np.array([0.0, -1.0, 0.0]), 1.0                            # level camera 1 m above the floor (y optical axis points down)
        plane = ST.Plane(up, hc)
        vv, uu = np.mgrid[400:440:4, 280:360:4]
        z = FY * hc / (vv - CY)
        pts = np.stack([(uu - CX) * z / FX, (vv - CY) * z / FY, z], -1).reshape(-1, 3)
        self.assertFalse(ST.ground_keep(pts, plane).any())
        self.assertEqual(ST.keep_mask(pts, ST.GRID, None)[0], 'ok')          # without the plane the same patch is a mask
        self.assertEqual(ST.keep_mask(pts[ST.ground_keep(pts, plane)], ST.GRID, plane)[0], 'few_px')
        # a person standing on it: the feet (< 10 cm) are removed, the rest stays
        y = np.linspace(hc - 1.7, hc, 60)                                   # optical y of heights 1.7 .. 0
        pp = np.stack([np.zeros(60), y, np.full(60, 3.0)], -1)
        k = ST.ground_keep(pp, plane)
        self.assertEqual(int((~k).sum()), int((hc - y < 0.10).sum()))
        # core level: floor patch only -> no kept mask, no detection
        d = np.full((H, W), np.nan, np.float32)
        vg, ug = np.mgrid[0:H, 0:W]
        floor = vg > CY + 5
        d[floor] = (FY * hc / (vg[floor] - CY)).astype(np.float32)
        m = np.zeros((H, W), bool)
        m[400:440, 280:360] = True
        o = mkcore().process(100.0, self.g, d, ST.NumpyMasks(m[None]), (np.eye(3), np.zeros(3)), plane)
        self.assertEqual((o.frame['n_masks_raw'], o.frame['n_after_size'], len(o.dets)), (1, 0, 0))

    def test_t10_tall_mask_dropped(self):
        def col(h, w, z=3.0):                                                # h, w = the robust (5-95 %) extents wanted; uniform points span them / 0.9
            h, w = h / 0.9, w / 0.9
            y = np.linspace(-h / 2, h / 2, 40)
            x = np.linspace(-w / 2, w / 2, 40)
            xx, yy = np.meshgrid(x, y)
            return np.stack([xx.ravel(), yy.ravel(), np.full(xx.size, z)], -1)
        self.assertEqual(ST.keep_mask(col(2.6, 0.5), ST.GRID, None)[0], 'size')
        self.assertEqual(ST.keep_mask(col(2.4, 0.5), ST.GRID, None)[0], 'ok')
        self.assertEqual(ST.keep_mask(col(1.0, 2.1), ST.GRID, None)[0], 'size')
        self.assertEqual(ST.keep_mask(col(1.0, 1.9), ST.GRID, None)[0], 'ok')
        # tilted camera: the vertical is the plane's up vector, not the optical y
        a = np.deg2rad(30)
        up = np.array([0.0, -np.cos(a), np.sin(a)])                         # camera pitched: up has a z component
        p = col(0.5, 0.5)                                                   # a patch of 0.5 x 0.5 in the optical x-y plane
        self.assertLess(ST.gravity_extent(p, up)[2], 0.5)                   # its vertical extent is shorter than 0.5

    def test_t11_zmax_from_params(self):
        self.assertEqual(ST.zmax_from_params(7, 1.0), 7.0)
        self.assertAlmostEqual(ST.zmax_from_params(4500, 1000), 4.5)
        d = np.full((H, W), 6.5, np.float32)                                # 6.5 m: inside 7.0 (Arena), outside 4.5 (dev bag); masktrack's ZMAX 6.0 would cut it
        m = np.zeros((H, W), bool)
        m[200:300, 250:350] = True
        for zmax, n_expect in ((7.0, 1), (4.5, 0)):
            c = ST.SegFirstCore(FX, FY, CX, CY, zmax=zmax)
            o = c.process(100.0, self.g, d, ST.NumpyMasks(m[None]), (np.eye(3), np.zeros(3)), None)
            self.assertEqual(o.frame['n_after_size'], n_expect, zmax)


class ExclusivePartition(unittest.TestCase):
    """impl_plan section 12: outermost-first exclusive segmentation before votes, seeds, claims and births."""

    def setUp(self):
        self.g = scene()

    def test_nested_body_and_torso_give_one_segment(self):
        body, torso = rect(*OBJ), rect(120, 200, 220, 300)
        d = depth_with((OBJ, 2.0))
        core = mkcore()
        o = run(core, 0, self.g, d, [torso, body])                   # order in the input must not matter
        self.assertEqual((o.frame['n_after_size'], o.frame['n_segments'], o.frame['n_nested_dropped']), (2, 1, 1))
        self.assertEqual([(x.event, x.masks) for x in o.dets], [('birth', [1])])
        tid = o.dets[0].tid
        for k in (1, 2):
            o = run(core, k, self.g, d, [torso, body])
            self.assertEqual([(x.tid, x.event) for x in o.dets], [(tid, 'claim')])
            self.assertEqual(o.frame['n_merge_masks'], 0)
        self.assertEqual(sorted(core.table.tracks), [tid])
        # the contrast: without the partition the nested pair gives two births and, from the next frame, a merge
        c2 = mkcore(exclusive=False)
        o = run(c2, 0, self.g, d, [torso, body])
        self.assertEqual(len(o.dets), 2)
        o = run(c2, 1, self.g, d, [torso, body])
        self.assertGreaterEqual(o.frame['n_merge_masks'], 1)

    def test_two_disjoint_parts_are_united_by_the_depth_band(self):
        body, torso = rect(*OBJ), rect(120, 200, 220, 300)
        top, bot, inner = rect(100, 220, 200, 320), rect(220, 300, 200, 320), rect(120, 180, 230, 290)
        d = depth_with((OBJ, 2.0))
        core = mkcore()
        run(core, 0, self.g, d, [body, torso])
        o = run(core, 1, self.g, d, [body, torso])
        tid = o.dets[0].tid
        o = run(core, 2, self.g, d, [top, bot, inner])               # no whole-body mask this frame; `inner` is nested in `top`
        self.assertEqual(o.frame['n_segments'], 2)
        self.assertEqual([(x.tid, x.event, sorted(x.masks)) for x in o.dets], [(tid, 'union', [0, 1])])
        self.assertEqual(len(core.table.tracks), 1)

    def test_nested_remnant_below_half_is_dropped_above_half_is_kept(self):
        A = rect(100, 300, 200, 320)
        d = depth_with(((100, 420, 200, 320), 2.0))
        B_nested = rect(160, 340, 200, 320)                          # 140 of 180 rows inside A: 22 % remnant -> dropped
        B_apart = rect(250, 420, 200, 320)                           # 50 of 170 rows inside A: 71 % remnant -> kept
        o = run(mkcore(), 0, self.g, d, [B_nested, A])
        self.assertEqual((o.frame['n_segments'], o.frame['n_nested_dropped']), (1, 1))
        o = run(mkcore(), 0, self.g, d, [B_apart, A])
        self.assertEqual((o.frame['n_segments'], o.frame['n_nested_dropped']), (2, 0))
        self.assertEqual([j for j, _ in o.segs], [1, 0])             # outermost (A, input index 1) first
        # the kept remnant is exclusive: its geometry comes from the pixels A did not take (rows 300..420 only)
        sel = [np.abs(p[:, 1]).max() for _, p in o.segs]            # optical y of the lifted pixels: A rows 100..300, remnant rows 300..420
        self.assertGreater(max(sel), 0)
        ya, yb = o.segs[0][1][:, 1], o.segs[1][1][:, 1]
        self.assertLess(ya.max(), yb.min() + 1e-6)                   # remnant lies below A (optical y grows downward)
        # the pure function: min_px rule and the order
        order, rem = ST.exclusive_partition([np.ones((10, 10), bool), np.ones((10, 10), bool)], [1600, 1600])
        self.assertEqual(order, [0])
        small = np.zeros((10, 10), bool)
        small[:3, :3] = True                                         # 9 cells = 144 px < 500 px
        self.assertEqual(ST.exclusive_partition([small], [144])[0], [])

    def test_person_beside_pillar_as_separate_masks_gives_two_segments(self):
        person, pillar = (100, 300, 200, 300), (60, 330, 310, 380)
        d = depth_with((person, 2.0), (pillar, 3.5), bg=6.0)
        core = mkcore()
        o = run(core, 0, self.g, d, [rect(*person), rect(*pillar)])
        self.assertEqual((o.frame['n_segments'], len(o.dets)), (2, 2))
        ids = sorted(x.tid for x in o.dets)
        o = run(core, 1, self.g, d, [rect(*pillar), rect(*person)])
        self.assertEqual(sorted((x.tid, x.event) for x in o.dets), [(ids[0], 'claim'), (ids[1], 'claim')])
        self.assertEqual(o.frame['n_merge_masks'], 0)

    def test_outer_glued_mask_wins_over_the_person_inside_it(self):   # the named risk (b) of section 12: measured, not hidden
        person, pillar = (100, 300, 200, 300), (60, 330, 310, 380)
        d = depth_with(((60, 330, 200, 380), 2.0), bg=6.0)
        glued = rect(60, 330, 200, 380)
        o = run(mkcore(), 0, self.g, d, [rect(*person), glued])
        self.assertEqual((o.frame['n_segments'], o.frame['n_nested_dropped']), (1, 1))
        self.assertEqual(o.dets[0].masks, [1])


class F1F2(unittest.TestCase):
    """impl_plan section 14: F1 tentative -> confirmed tracks (n_init = 3), F2 fragment absorption at birth."""

    def setUp(self):
        self.g = scene()

    def test_f1_tentative_publishes_nothing_confirmed_on_third_claim(self):
        core = mkcore(n_init=3)
        d = depth_with((OBJ, 2.0))
        full = rect(*OBJ)
        o = run(core, 0, self.g, d, [full])
        self.assertEqual(o.dets, [])                                        # birth frame: tentative, nothing published
        self.assertEqual(o.frame['n_births'], 1)
        self.assertEqual(o.frame['n_tentative'], 1)
        tid = list(core.table.tracks)[0]
        self.assertFalse(core.table.tracks[tid].confirmed)
        self.assertEqual({r['tid']: r['event'] for r in o.rows}, {tid: 'birth'})
        o = run(core, 1, self.g, d, [full])
        self.assertEqual((o.dets, o.readings), ([], {}))                    # second claim: still tentative, no detection and no velocity reading
        self.assertEqual([r['event'] for r in o.rows], ['tentative'])
        o = run(core, 2, self.g, d, [full])                                 # third claim, the birth included: confirmed, publishes
        self.assertEqual([(x.tid, x.event, x.centre_src) for x in o.dets], [(tid, 'confirmed', 'mask')])
        self.assertEqual((o.frame['n_confirmed'], o.frame['n_tentative']), (1, 0))
        o = run(core, 3, self.g, d, [full])
        self.assertEqual([(x.tid, x.event) for x in o.dets], [(tid, 'claim')])
        o = run(core, 4, self.g, d, [])                                     # confirmed track coasts on points (pre-F1 behaviour)
        self.assertEqual([x.centre_src for x in o.dets], ['points'])

    def test_f1_no_coasting_before_confirmation_and_death_by_max_age(self):
        core = mkcore(n_init=3)
        d = depth_with((OBJ, 2.0))
        o = run(core, 0, self.g, d, [rect(*OBJ)])
        tid = list(core.table.tracks)[0]
        died = None
        for k in range(1, 30):
            o = run(core, k, self.g, d, [])
            self.assertEqual(o.dets, [], k)                                 # tentative never coasts on points
            if tid in o.dead and died is None:
                died = k
        self.assertEqual(died, 11)                                          # last claim = birth at k=0; dead when age > 0.7 s: k=11 (0.733 s at 15 Hz)
        self.assertEqual(len(core.table.tracks), 0)

    def test_f1_a_fragment_that_vanishes_never_publishes(self):
        core = mkcore(n_init=3)
        d = depth_with((OBJ, 2.0))
        frag = rect(100, 140, 200, 240)
        pub = 0
        o = run(core, 0, self.g, d, [rect(*OBJ)])
        for k in range(1, 16):
            o = run(core, k, self.g, d, [rect(*OBJ)] if k < 2 else [])
            pub += len(o.dets)
        self.assertEqual(pub, 0)                                            # claimed twice only (birth + one claim): never confirmed, never published
        self.assertEqual(len(core.table.tracks), 0)

    def _confirmed_object(self, core, d, full):
        for k in range(3):
            o = run(core, k, self.g, d, [full])
        self.assertEqual(o.dets[0].event, 'confirmed')
        return o.dets[0].tid

    def test_f2_adjacent_fragment_in_box_and_band_is_absorbed(self):
        d = depth_with((OBJ, 2.0), ((100, 300, 320, 345), 2.0))
        full, frag = rect(*OBJ), rect(100, 300, 320, 345)
        for absorb in (False, True):
            core = mkcore(n_init=3, absorb=absorb)
            tid = self._confirmed_object(core, depth_with((OBJ, 2.0)), full)
            o = run(core, 3, self.g, d, [full, frag])
            if absorb:
                self.assertEqual(sorted(core.table.tracks), [tid])         # no new track
                self.assertEqual([(x.tid, x.event, sorted(x.masks)) for x in o.dets], [(tid, 'absorbed', [0, 1])])
                self.assertEqual((o.frame['n_births'], o.frame['n_absorbed']), (0, 1))
                self.assertEqual(len(o.absorbs), 1)
                self.assertEqual(o.absorbs[0]['tid'], tid)
                self.assertLess(abs(o.absorbs[0]['z'] - 2.0), 0.05)
                self.assertGreater(o.dets[0].extent[0], 0.42)              # the union box now includes the fragment (5-95 % width 0.44 vs 0.36 for the body alone)
            else:
                self.assertEqual(len(core.table.tracks), 2)                # the fragment is a (tentative) track of its own
                self.assertEqual(o.frame['n_births'], 1)
                self.assertEqual([x.tid for x in o.dets], [tid])           # F1 alone: it publishes nothing yet

    def test_f2_outside_band_or_box_is_not_absorbed(self):
        full = rect(*OBJ)
        far_z = rect(100, 300, 320, 345)                                   # adjacent in the image, 3.5 m behind
        far_x = rect(100, 300, 500, 540)                                   # same depth, 0.9 m to the side
        for frag, rows_d in ((far_z, ((100, 300, 320, 345), 3.5)), (far_x, ((100, 300, 500, 540), 2.0))):
            core = mkcore(n_init=3, absorb=True)
            tid = self._confirmed_object(core, depth_with((OBJ, 2.0)), full)
            o = run(core, 3, self.g, depth_with((OBJ, 2.0), rows_d), [full, frag])
            self.assertEqual(o.frame['n_absorbed'], 0)
            self.assertEqual(len(core.table.tracks), 2)

    def test_f2_only_confirmed_tracks_absorb(self):
        d = depth_with((OBJ, 2.0), ((100, 300, 320, 345), 2.0))
        full, frag = rect(*OBJ), rect(100, 300, 320, 345)
        core = mkcore(n_init=3, absorb=True)
        run(core, 0, self.g, depth_with((OBJ, 2.0)), [full])
        o = run(core, 1, self.g, d, [full, frag])                          # the object is tentative (2 claims): the fragment is born, not absorbed
        self.assertEqual((o.frame['n_absorbed'], len(core.table.tracks)), (0, 2))

    def test_absorb_target_pure(self):
        c, e = np.array([0.0, 0.0, 2.0]), np.array([0.4, 1.0, 0.3])
        cand = [(7, c, e, 2.0, 0.3)]
        self.assertEqual(ST.absorb_target([0.4, 0.0, 2.0], 2.0, cand), 7)       # half-width 0.2 + margin 0.3 = 0.5
        self.assertIsNone(ST.absorb_target([0.6, 0.0, 2.0], 2.0, cand))         # beyond the inflated half-width
        self.assertIsNone(ST.absorb_target([0.0, 0.0, 2.0], 2.7, cand))         # outside the depth band 2.0 +- 0.15 +- 0.3
        self.assertEqual(ST.absorb_target([0.0, 0.0, 2.0], 2.4, cand), 7)       # inside it
        near = (9, np.array([0.5, 0.0, 2.0]), e, 2.0, 0.3)
        self.assertEqual(ST.absorb_target([0.1, 0.0, 2.0], 2.0, cand + [near]), 7)    # inside both boxes: the smaller normalised offset wins
        self.assertEqual(ST.absorb_target([0.35, 0.0, 2.0], 2.0, cand + [near]), 9)


class T8Velocity(unittest.TestCase):
    def test_velocity_vec_equals_masktrack(self):
        rng = np.random.RandomState(3)
        P, W_ = 120, 0.3
        stamp = 200.0
        dts = 1 / 15.0
        node = object.__new__(MT.MaskTrackNode)
        node.W, node.sigma_floor = W_, MT.SIGMA_FLOOR
        node.pts = np.stack([rng.uniform(0, 600, P), rng.uniform(0, 479, P)], 1).astype(np.float32)
        node.pid = np.arange(P)
        node.hist = {}
        K = ST.HIST_K
        stamps = np.full((P, K), np.nan)
        pos = np.full((P, K, 3), np.nan)
        for i in range(P):
            n = rng.randint(1, 9)                                           # chain lengths 1..8 samples (some too short for the span rule)
            ts = [stamp - (n - 1 - j) * dts + (rng.uniform(-1e-3, 1e-3) if j < n - 1 else 0.0) for j in range(n)]
            if i % 17 == 0:
                ts[-1] = stamp - dts                                        # not updated at `stamp`: skipped by both
            v0 = rng.normal(0, 0.5, 3)
            ps_ = [rng.normal(0, 1, 3) + v0 * (t - ts[0]) + rng.normal(0, 0.01, 3) for t in ts]
            node.hist[i] = list(zip(ts, ps_))
            stamps[i, K - n:] = ts
            pos[i, K - n:] = ps_
        mm = np.zeros((480, 640), bool)
        mm[:, :400] = True                                                   # about 2/3 of the points are inside
        R = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        n0, v0_, S0, n_in = node._velocity(stamp, mm, (R,))
        inside = (node.pts[:, 0] < 399.5)
        n1, v1, S1 = ST.velocity_vec(stamps[inside], pos[inside], stamp, W_, R)
        self.assertGreater(n0, 10)
        self.assertEqual(n0, n1)
        self.assertLess(np.abs(v0_ - v1).max(), 1e-12)
        self.assertLess(np.abs(S0 - S1).max(), 1e-12)
        # nothing selected / no chain
        self.assertEqual(ST.velocity_vec(stamps[:0], pos[:0], stamp, W_)[0], 0)

    def test_pointset_trim_matches_masktrack_pop_rule(self):
        ps = ST.PointSet()
        ps.add(np.zeros((1, 2)), [0], np.zeros((1, 3)), np.zeros((1, 3)), 0.0)
        for k in range(1, 20):
            t = k / 15.0
            ps.advance(np.array([True]), np.zeros((1, 2)), np.zeros((1, 3)), np.full((1, 3), t), t)
            ps.trim(t, 0.45)
            ages = t - ps.stamps[0][np.isfinite(ps.stamps[0])]
            self.assertLessEqual(ages.max(), 0.45 + 1e-9) if len(ages) > 2 else None
            self.assertGreaterEqual(len(ages), min(k + 1, 2))


class DiagDump(unittest.TestCase):
    """Link-1 diagnostic (core.diag): switching it on changes no output; the rows carry the filter that dropped each mask."""

    def _frames(self, k):
        d = depth_with((OBJ, 2.0))
        d[0:480, 0:60] = 9.0                                            # beyond the 7 m range
        big = rect(0, 480, 60, 640)                                     # wall-sized: too large in extent
        full = rect(*OBJ)
        part = rect(100, 200, 200, 320)                                 # nested in `full`
        tiny = rect(10, 20, 100, 110)                                   # < 500 px
        far = rect(0, 480, 0, 60)                                       # all beyond range
        return d, [full, part, big, tiny, far]

    def test_diag_off_equals_on_and_rows(self):
        g = scene()
        c0, c1 = mkcore(n_init=3, absorb=True), mkcore(n_init=3, absorb=True, diag=True)
        for k in range(6):
            d, masks = self._frames(k)
            o0 = run(c0, k, g, d, masks)
            o1 = run(c1, k, g, d, masks)
            self.assertIsNone(o0.diag_job)
            o1.diag, o1.diag_labels = o1.diag_job.compute()
            self.assertEqual(len(o1.diag), len(masks))
            self.assertEqual([(x.tid, x.event, x.has_mask, x.n_pts, x.mask_px) for x in o0.dets], [(x.tid, x.event, x.has_mask, x.n_pts, x.mask_px) for x in o1.dets])
            for x, y in zip(o0.dets, o1.dets):
                np.testing.assert_array_equal(x.centre, y.centre)
                np.testing.assert_array_equal(x.extent, y.extent)
            self.assertEqual(o0.readings.keys(), o1.readings.keys())
            self.assertEqual(o0.rows, o1.rows)
            self.assertEqual({k_: v for k_, v in o0.frame.items() if not k_.startswith('ms_')}, {k_: v for k_, v in o1.frame.items() if not k_.startswith('ms_')})
            self.assertEqual(o0.dead, o1.dead)
        drops = [r['drop'] for r in o1.diag]
        self.assertEqual(drops, ['none', 'nested', 'size', 'below500', 'range'])
        self.assertGreaterEqual(o1.diag[0]['tid'], 0)
        self.assertEqual(o1.diag[0]['state'], 'confirmed')
        self.assertEqual(o1.diag[0]['published'], 1)
        self.assertGreater(o1.diag[0]['n_pts_in'], 10)
        self.assertEqual(o1.diag[1]['tid'], -1)
        self.assertAlmostEqual(o1.diag[0]['med_depth'], 2.0, places=3)
        self.assertAlmostEqual(o1.diag[0]['cz'], 2.0, delta=0.05)
        small, large = o1.diag_labels
        self.assertEqual(small.shape, (H // 4, W // 4))
        self.assertEqual(int(small[30, 70]), 2)                         # the nested part is the smallest cover at its cells, the full mask the largest
        self.assertEqual(int(large[30, 70]), 3)                         # wall-sized mask 3 is larger than `full`
        self.assertEqual(int(small[0, 0]), 5)

    def test_diag_logs_write(self):
        import gzip
        import tempfile
        g = scene()
        c = mkcore(diag=True)
        d, masks = self._frames(0)
        o = run(c, 0, g, d, masks)
        o.diag, o.diag_labels = o.diag_job.compute()
        with tempfile.TemporaryDirectory() as td:
            lg = ST.DiagLogs(td)
            lg.write(o.stamp, o.diag, o.diag_labels)
            lg.close()
            lines = gzip.open(td + '/segfirst_diag.csv.gz', 'rt').read().strip().split('\n')
            self.assertEqual(len(lines), 1 + len(masks))
            self.assertEqual(lines[0].split(','), list(ST.DIAG_COLS))
            self.assertTrue(all(len(l.split(',')) == len(ST.DIAG_COLS) for l in lines))
            b = gzip.open(td + '/segfirst_diag_labels.bin.gz', 'rb').read()
            self.assertEqual(len(b), 8 + 8 + 2 * (H // 4) * (W // 4))


if __name__ == '__main__':
    unittest.main()
