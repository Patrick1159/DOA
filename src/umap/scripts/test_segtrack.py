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
        votes = np.array([[ST.V_MIN - 1, 1], [0, 0]])      # top vote one below V_MIN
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


# ------------------------------------------------------------------------------------------------- speed-ups must not change a bit (2026-11-25)
def legacy_mask_stats(mg, valid, xyz, ug, vg, Wd, H, plane):
    """The per-mask loop of SegFirstCore.process before the batched mask_stats (verbatim apart from the function wrapper)."""
    import collections
    G = ST.GRID
    kept, kinfo, n_rg, reasons = [], {}, 0, collections.Counter()
    dg_reason = {}
    for j in range(mg.shape[0]):
        sel = mg[j] & valid
        pts = xyz[sel]
        if len(pts) * G * G >= ST.MIN_MASK_VALID_PX:
            n_rg += 1
        reason, c, e = ST.keep_mask(pts, G, plane)
        reasons[reason] += 1
        dg_reason[j] = reason
        if reason != 'ok':
            continue
        iu = np.nonzero(sel.any(axis=0))[0]
        iv = np.nonzero(sel.any(axis=1))[0]
        kinfo[j] = dict(sel=sel, pts=pts, centre=c, extent=e, z=float(np.median(pts[:, 2])), px=len(pts) * G * G,
                        box=(max(ug[iu[0]] - G // 2, 0), max(vg[iv[0]] - G // 2, 0), min(ug[iu[-1]] + G // 2, Wd), min(vg[iv[-1]] + G // 2, H)))
        kept.append(j)
    return kept, kinfo, n_rg, dg_reason


def legacy_seed_corners(core, masks, kept, kinfo, ks, n_in, own_pts, gray, seed_valid):
    """The seeding of one track before the cached / boundingRect version (verbatim: per-track full masks from the source, np.nonzero box)."""
    H, Wd = gray.shape
    m = np.zeros((H, Wd), np.uint8)
    for k in ks:
        mk = masks.full(kept[k]).astype(np.uint8)
        if core.exclusive:
            for k2 in range(k):
                if (kinfo[kept[k2]]['sel'] & kinfo[kept[k]]['sel']).any():
                    mk &= 1 - masks.full(kept[k2]).astype(np.uint8)
        m |= mk
    m &= seed_valid
    er = cv2.erode(m, np.ones((ST.ERODE_K, ST.ERODE_K), np.uint8), iterations=core.erode_it)
    ys, xs = np.nonzero(er)
    if not len(ys):
        return None
    pad = 8
    y0, y1, x0, x1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, H), max(xs.min() - pad, 0), min(xs.max() + pad + 1, Wd)
    for p in own_pts:
        cv2.circle(er, (int(round(p[0])), int(round(p[1]))), core.min_dist, 0, -1)
    cn = cv2.goodFeaturesToTrack(gray[y0:y1, x0:x1], maxCorners=ST.N_TARGET - n_in, qualityLevel=core.seed_quality, minDistance=core.min_dist,
                                 mask=er[y0:y1, x0:x1], blockSize=5)
    if cn is None:
        return None
    return cn.reshape(-1, 2) + np.array([x0, y0], np.float32)


def random_frame(seed):
    """Textured gray, depth with a few objects and holes, and a pile of overlapping masks: rectangles, nested parts, speckle, wall-sized, empty, edge-touching, 1 px."""
    rng = np.random.RandomState(seed)
    g = scene(seed)
    d = np.full((H, W), 5.5, np.float32)
    d[rng.rand(H, W) < 0.003] = 0
    ms = []
    for _ in range(rng.randint(3, 6)):
        y0, x0 = rng.randint(0, 300), rng.randint(0, 450)
        y1, x1 = y0 + rng.randint(60, 200), x0 + rng.randint(40, 180)
        d[y0:y1, x0:x1] = rng.uniform(1.5, 6.5)
        ms.append(rect(y0, y1, x0, x1))
        if rng.rand() < 0.7:
            a, b = rng.randint(y0, y1 - 20), rng.randint(x0, x1 - 20)
            ms.append(rect(a, a + rng.randint(10, 50), b, b + rng.randint(10, 60)))
    ms.append(rng.rand(H, W) < 0.01)
    ms.append(np.ones((H, W), bool))
    ms.append(np.zeros((H, W), bool))
    ms.append(rect(0, 1, 0, 1))
    ms.append(rect(400, 480, 560, 640))
    return g, d, np.array([ms[i] for i in rng.permutation(len(ms))], bool)


class IdenticalSpeedups(unittest.TestCase):
    """Old (verbatim copies above) and new mask statistics / seeding on the same synthetic frames: exactly equal points, boxes and statistics (hard acceptance of the speed round)."""

    def _setup(self, seed, with_plane):
        g, d, ms = random_frame(seed)
        core = mkcore(n_init=3, absorb=True)
        plane = ST.plane_from_tf(0.05, 0.0, 0.0, 0.99, 1.1) if with_plane else None
        xyz, ug, vg = core._grid_xyz(d, H, W)
        with np.errstate(invalid='ignore'):
            valid = np.isfinite(xyz[..., 2]) & (xyz[..., 2] > ST.ZMIN) & (xyz[..., 2] < core.zmax)
            if plane is not None:
                valid &= (xyz @ plane.up + plane.t_z) >= core.ground_z_max
        mg = ST.NumpyMasks(ms).grid()
        return g, d, ms, core, plane, xyz, ug, vg, valid, mg

    def test_mask_stats_equal(self):
        n_ok = 0
        for seed in range(8):
            for with_plane in (False, True):
                g, d, ms, core, plane, xyz, ug, vg, valid, mg = self._setup(seed, with_plane)
                k0, i0, n0, r0 = legacy_mask_stats(mg, valid, xyz, ug, vg, W, H, plane)
                k1, i1, n1, r1 = ST.mask_stats(mg, valid, xyz, ug, vg, W, H, plane)
                self.assertEqual(k0, k1)
                self.assertEqual(n0, n1)
                self.assertEqual([r0[j] for j in range(len(ms))], list(r1))
                for j in k0:
                    a, b = i0[j], i1[j]
                    self.assertEqual(a.keys(), b.keys())
                    for key in a:
                        np.testing.assert_array_equal(a[key], b[key])
                    self.assertEqual(tuple(int(v) for v in a['box']), b['box'])
                n_ok += len(k0)
        self.assertGreater(n_ok, 20)             # the frames do contain kept masks
        k, i, n, r = ST.mask_stats(np.zeros((0, H // 4, W // 4), bool), np.zeros((H // 4, W // 4), bool), None, None, None, W, H, None)
        self.assertEqual((k, i, n, r), ([], {}, 0, []))

    def test_percentile_formula_equals_numpy(self):
        """percentile_ranks + lerp_ranks on the sorted values reproduce np.percentile / np.median bit for bit (what the GPU path relies on); ties, odd and even counts."""
        rng = np.random.RandomState(11)
        for trial in range(400):
            n = int(rng.randint(32, 3000)) if trial % 5 else int(rng.randint(32, 40))
            x = rng.randn(n, 6) * rng.choice([1e-3, 1.0, 50.0])
            if trial % 3 == 0:
                x = np.round(x * 4) / 4                                           # many ties
            if trial % 7 == 0:
                x[:, 2] = 3.25                                                    # constant column
            srt = np.sort(x, axis=0)
            prev, nxt, gamma = ST.percentile_ranks(np.array([n]))
            res = ST.lerp_ranks(srt[prev[0]], srt[nxt[0]], gamma[0][:, None])    # (2, 6)
            ref = np.percentile(x, ST.EXTENT_PCT, axis=0)
            np.testing.assert_array_equal(res, ref)
            z = (srt[(n - 1) // 2, 2] + srt[n // 2, 2]) / 2.0
            self.assertEqual(float(z), float(np.median(x[:, 2])))

    def test_seeding_equal(self):
        n_seeded = 0
        for seed in range(8):
            for with_plane in (False, True):
                g, d, ms, core, plane, xyz, ug, vg, valid, mg = self._setup(seed, with_plane)
                masks = ST.NumpyMasks(ms)
                kept, kinfo, _, _ = ST.mask_stats(mg, valid, xyz, ug, vg, W, H, plane)
                if not kept:
                    continue
                order, rem = ST.exclusive_partition([kinfo[j]['sel'] for j in kept], [kinfo[j]['px'] for j in kept])
                kept = [kept[i] for i in order]
                seed_valid = core._seed_valid(d, plane)
                rng = np.random.RandomState(seed)
                groups = [[k] for k in range(len(kept))] + ([[0, len(kept) - 1]] if len(kept) > 1 else [])
                ovl = ST.segment_overlap([kinfo[j]['sel'] for j in kept])
                regions = ST.seed_regions_cpu(masks.full, groups, kept, ovl, seed_valid, core.erode_it, H, W)      # all groups in one call, as in post()
                for ks, region in zip(groups, regions):
                    own = np.float32(rng.rand(rng.randint(0, 5), 2) * [W, H])
                    n_in = len(own)
                    a = legacy_seed_corners(core, masks, kept, kinfo, ks, n_in, own, g, seed_valid)
                    b = core._seed_corners(region, n_in, own, g)
                    self.assertEqual(a is None, b is None)
                    if a is not None:
                        self.assertEqual(a.dtype, b.dtype)
                        np.testing.assert_array_equal(a, b)
                        n_seeded += len(a)
        self.assertGreater(n_seeded, 50)

    def test_raw_masks_not_modified_and_overlap_matrix(self):
        g, d, ms, core, plane, xyz, ug, vg, valid, mg = self._setup(1, False)
        masks = ST.NumpyMasks(ms.copy())
        kept, kinfo, _, _ = ST.mask_stats(mg, valid, xyz, ug, vg, W, H, plane)
        sels = [kinfo[j]['sel'] for j in kept]
        ovl = ST.segment_overlap(sels)
        for k in range(len(kept)):
            for k2 in range(len(kept)):
                self.assertEqual(bool(ovl[k, k2]), k2 < k and bool((sels[k] & sels[k2]).any()))
        ST.seed_regions_cpu(masks.full, [list(range(len(kept)))], kept, ovl, core._seed_valid(d, plane), core.erode_it, H, W)
        np.testing.assert_array_equal(masks.m, ms)

    def test_circle_on_crop_equals_circle_on_full_image(self):
        rng = np.random.RandomState(5)
        for _ in range(200):
            er = (rng.rand(H, W) < 0.5).astype(np.uint8)
            x0, y0 = rng.randint(0, W - 60), rng.randint(0, H - 60)
            x1, y1 = x0 + rng.randint(1, 60), y0 + rng.randint(1, 60)
            pts = np.float32(rng.rand(6, 2) * [W + 40, H + 40] - 20)               # also centres outside the crop and the image
            r = rng.randint(1, 12)
            full, crop = er.copy(), er[y0:y1, x0:x1].copy()
            for p in pts:
                cv2.circle(full, (int(round(p[0])), int(round(p[1]))), r, 0, -1)
                cv2.circle(crop, (int(round(p[0])) - x0, int(round(p[1])) - y0), r, 0, -1)
            np.testing.assert_array_equal(full[y0:y1, x0:x1], crop)

    def test_bounding_rect_equals_nonzero(self):
        rng = np.random.RandomState(3)
        for _ in range(300):
            e = np.zeros((H, W), np.uint8)
            for _ in range(rng.randint(0, 4)):
                y, x = rng.randint(0, H), rng.randint(0, W)
                e[y:y + rng.randint(1, 60), x:x + rng.randint(1, 60)] = 1
            x0, y0, w, h = cv2.boundingRect(e)
            ys, xs = np.nonzero(e)
            if not len(ys):
                self.assertEqual(w * h, 0)
            else:
                self.assertEqual((x0, y0, x0 + w - 1, y0 + h - 1), (xs.min(), ys.min(), xs.max(), ys.max()))

    def test_frame_columns_appended_only(self):
        old = ('stamp', 'n_masks_raw', 'n_after_range_ground', 'n_after_size', 'n_tracks', 'n_det', 'n_pts', 'ms_sam', 'ms_stats', 'ms_klt', 'ms_assoc', 'ms_seed',
               'ms_vel', 'ms_pub', 'ms_total', 'n_births', 'n_split_births', 'n_merge_masks', 'n_seeded', 'n_dead', 'ms_part', 'n_segments', 'n_nested_dropped', 'n_absorbed',
               'n_confirmed', 'n_tentative')
        self.assertEqual(ST.FRAME_COLS[:len(old)], old)
        self.assertGreater(len(ST.FRAME_COLS), len(old))
        self.assertEqual(len(set(ST.FRAME_COLS)), len(ST.FRAME_COLS))

    def test_frame_log_with_timers(self):
        import gzip
        import tempfile
        core = mkcore()
        g, d, ms = random_frame(2)
        o = core.process(100.0, g, d, ST.NumpyMasks(ms), (np.eye(3), np.zeros(3)), None)
        extra = {k: 1.5 for k in ST.FRAME_COLS[26:]}
        with tempfile.TemporaryDirectory() as td:
            lg = ST.SegLogs(td)
            lg.write(o, ms_sam=1.0, ms_pub=2.0, ms_total=3.0, extra=extra)
            lg.write(o)                                                       # the offline driver: no timers, empty cells
            lg.close()
            rows = gzip.open(td + '/segfirst_frame.csv.gz', 'rt').read().strip().split('\n')
            self.assertEqual(rows[0].split(','), list(ST.FRAME_COLS))
            r1, r2 = [r.split(',') for r in rows[1:]]
            self.assertEqual(len(r1), len(ST.FRAME_COLS))
            self.assertEqual(len(r2), len(ST.FRAME_COLS))
            i = ST.FRAME_COLS.index('ms_gap')
            self.assertEqual((r1[i], r2[i]), ('1.5', ''))
            self.assertEqual(r1[ST.FRAME_COLS.index('ms_total')], '3')


# ------------------------------------------------------------------------------------------------- phase 2: pre + post equals the old process (2026-11-25)
def _sequence(seed, n=14):
    """A multi-frame synthetic sequence: the textured scene scrolls by 3 px per frame, objects (rects, nested, over-segmented, speckle, wall) at changing depths, a plane on most frames."""
    rng = np.random.RandomState(seed)
    g0 = scene(seed)
    frames = []
    for k in range(n):
        g = np.roll(g0, 3 * k, axis=1)
        d = np.full((H, W), 5.5, np.float32)
        d[rng.rand(H, W) < 0.002] = 0
        ms = []
        for i in range(3 + (k % 3)):
            y0, x0 = 60 + 90 * (i % 3), 40 + 160 * i + 3 * k
            y1, x1 = y0 + 110 + 10 * i, x0 + 90 + 10 * (k % 4)
            d[y0:y1, x0:x1] = 1.8 + 0.7 * i + 0.02 * k
            ms.append(rect(y0, y1, x0, x1))
            if i % 2 == 0:
                ms.append(rect(y0 + 10, y0 + 60, x0 + 10, x0 + 50))                  # nested part
            if i == 1 and k % 2:
                ms.append(rect(y0, y1, x0 + 90, x0 + 130))                           # fragment beside it
        ms.append(rng.rand(H, W) < 0.01)
        if k % 4 == 3:
            ms.append(np.ones((H, W), bool))
        T = (np.eye(3), np.array([0.01 * k, 0.0, 0.02 * k]))
        plane = ST.plane_from_tf(0.04, 0.0, 0.0, 0.99, 1.1) if k % 5 != 4 else None
        frames.append((100.0 + k / 15.0, g, d, np.array([ms[i] for i in rng.permutation(len(ms))], bool), None if k == 9 else T, plane))
    return frames


def _same(a, b, path='out'):
    import dataclasses
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        assert type(a).__name__ == type(b).__name__, path
        for f in dataclasses.fields(a):
            _same(getattr(a, f.name), getattr(b, f.name), path + '.' + f.name)
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), (path, sorted(a.keys()), sorted(b.keys()))
        for k in a:
            if isinstance(k, str) and k.startswith('ms_') and path.endswith("['frame']"):
                continue                                                            # timings differ
            _same(a[k], b[k], '%s[%r]' % (path, k))
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), (path, len(a), len(b))
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, '%s[%d]' % (path, i))
    elif isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and a.shape == b.shape, path
        np.testing.assert_array_equal(a, b, err_msg=path)
    elif isinstance(a, float) and np.isnan(a):
        assert isinstance(b, float) and np.isnan(b), path
    elif hasattr(a, 'compute') or a is None:
        assert (a is None) == (b is None), path
    else:
        assert a == b, (path, a, b)


class PrePostEqualsProcess(unittest.TestCase):
    """The phase-1 process() (ref_segtrack_p1, a frozen copy) against the new pre() + post() (and the new process() wrapper) on stateful multi-frame sequences, every output compared."""

    def _run(self, seed, **kw):
        import ref_segtrack_p1 as RS
        a = RS.SegFirstCore(FX, FY, CX, CY, zmax=7.0, **kw)
        b = ST.SegFirstCore(FX, FY, CX, CY, zmax=7.0, **kw)
        c = ST.SegFirstCore(FX, FY, CX, CY, zmax=7.0, **kw)
        n_dets = n_seeded = 0
        for k, (stamp, g, d, ms, T, plane) in enumerate(_sequence(seed)):
            a.want_viz = b.want_viz = c.want_viz = (k % 2 == 0)
            conf = np.linspace(0.4, 0.9, len(ms)).astype(np.float32)
            oa = a.process(stamp, g, d, RS.NumpyMasks(ms), T, plane, conf)
            pr = b.pre(stamp, g, d, T, plane)
            ob = b.post(pr, ST.NumpyMasks(ms), conf)
            oc = c.process(stamp, g, d, ST.NumpyMasks(ms), T, plane, conf)
            for o in (ob, oc):
                _same(dict(dets=oa.dets, readings=oa.readings, rows=oa.rows, frame=oa.frame, dead=oa.dead, segs=oa.segs, absorbs=oa.absorbs, viz=oa.viz),
                      dict(dets=o.dets, readings=o.readings, rows=o.rows, frame={k_: v for k_, v in o.frame.items() if k_ != 'ms_pre'}, dead=o.dead, segs=o.segs, absorbs=o.absorbs, viz=o.viz))
            if oa.diag_job is not None:
                ra, la = oa.diag_job.compute()
                rb, lb = ob.diag_job.compute()
                _same(ra, rb)
                _same(la, lb)
            _same(dict(pts=a.ps.pts, tid=a.ps.tid, pos=a.ps.pos, pc=a.ps.pc, st=a.ps.stamps), dict(pts=b.ps.pts, tid=b.ps.tid, pos=b.ps.pos, pc=b.ps.pc, st=b.ps.stamps))
            self.assertEqual(sorted(a.table.tracks), sorted(b.table.tracks))
            self.assertIn('ms_pre', ob.frame)
            n_dets += len(oa.dets)
            n_seeded += oa.frame['n_seeded']
        self.assertGreater(n_dets, 5)
        self.assertGreater(n_seeded, 100)

    def test_n_init_3_absorb(self):
        for seed in (0, 1, 2):
            self._run(seed, n_init=3, absorb=True)

    def test_n_init_1_no_absorb_diag(self):
        self._run(3, n_init=1, absorb=False, diag=True)

    def test_non_exclusive(self):
        self._run(4, n_init=1, absorb=False, exclusive=False)



class MinMaskScale(unittest.TestCase):
    def test_floor_scales_with_focal_length_squared(self):
        self.assertEqual(ST.min_mask_px_for(ST.FX_REF), ST.MIN_MASK_VALID_PX)
        self.assertEqual(ST.min_mask_px_for(337.0), int(round(500 * (337.0 / ST.FX_REF) ** 2)))   # Arena camera: 155
        self.assertEqual(ST.min_mask_px_for(2 * ST.FX_REF), 4 * ST.MIN_MASK_VALID_PX)
        self.assertGreaterEqual(ST.min_mask_px_for(1.0), 1)

if __name__ == '__main__':
    unittest.main()
