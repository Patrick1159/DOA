"""GPU path of segtrack_gpu.TorchMasks against the CPU path (segtrack.seed_regions_cpu): exactly equal seeding regions. Needs torch with CUDA, so it SKIPS on a laptop.
Run it as its own process (python3 -m pytest test_segtrack_gpu.py): test_masktrack_diag replaces torch by a stub in a shared process, and torch must be imported first."""
import os
import sys
import unittest

import faulthandler

import numpy as np
faulthandler.dump_traceback_later(240, exit=True)       # a hang must end the process (it holds the GPU lock), with a traceback
try:
    import torch
    HAVE = hasattr(torch, '__version__') and torch.cuda.is_available()
except Exception:
    HAVE = False

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
if HAVE:
    import segtrack_gpu as SG   # noqa: E402  (before test_segtrack: that one installs the torch stub)
import cv2  # noqa: E402
import segtrack as ST  # noqa: E402

# NOT imported from test_segtrack: that module installs a torch stub (test_masktrack_diag) in sys.modules, which must not happen in a process that uses the real CUDA torch
FX = FY = 605.0
CX, CY = 320.0, 240.0
H, W = 480, 640


def scene(seed=0):
    rng = np.random.RandomState(seed)
    return cv2.normalize(cv2.GaussianBlur(rng.randint(0, 255, (H, W)).astype(np.float32), (0, 0), 1.5), None, 20, 235, cv2.NORM_MINMAX).astype(np.uint8)


def rect(y0, y1, x0, x1):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


def mkcore(**kw):
    return ST.SegFirstCore(FX, FY, CX, CY, zmax=7.0, **kw)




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


def regions_equal(tc, a, b):
    tc.assertEqual(len(a), len(b))
    for x, y in zip(a, b):
        tc.assertEqual(x is None, y is None)
        if x is not None:
            tc.assertEqual(x[:2], y[:2])
            tc.assertEqual(x[2].dtype, y[2].dtype)
            np.testing.assert_array_equal(x[2], y[2])


@unittest.skipUnless(HAVE, 'needs torch + CUDA')
class GpuSeeding(unittest.TestCase):
    def _gpu(self, ms):
        return SG.TorchMasks(torch.as_tensor(ms.astype(np.float32), device='cuda'))

    def test_seed_regions_equal_cpu_on_synthetic_frames(self):
        n_regions = 0
        for seed in range(16):
            for with_plane in (False, True):
                g, d, ms = random_frame(seed)
                core = mkcore(n_init=3, absorb=True)
                plane = ST.plane_from_tf(0.05, 0.0, 0.0, 0.99, 1.1) if with_plane else None
                xyz, ug, vg = core._grid_xyz(d, H, W)
                with np.errstate(invalid='ignore'):
                    valid = np.isfinite(xyz[..., 2]) & (xyz[..., 2] > ST.ZMIN) & (xyz[..., 2] < core.zmax)
                mg = ST.NumpyMasks(ms).grid()
                kept, kinfo, _, _ = ST.mask_stats(mg, valid, xyz, ug, vg, W, H, plane)
                if not kept:
                    continue
                order, _ = ST.exclusive_partition([kinfo[j]['sel'] for j in kept], [kinfo[j]['px'] for j in kept])
                kept = [kept[i] for i in order]
                ovl = ST.segment_overlap([kinfo[j]['sel'] for j in kept])
                sv = core._seed_valid(d, plane)
                groups = [[k] for k in range(len(kept))] + ([[0, len(kept) - 1], list(range(len(kept)))] if len(kept) > 1 else [])
                for it in (1, 2, 3):
                    a = ST.seed_regions_cpu(ST.NumpyMasks(ms).full, groups, kept, ovl, sv, it, H, W)
                    b = self._gpu(ms).seed_regions(groups, kept, ovl, sv, it)
                    regions_equal(self, a, b)
                    n_regions += sum(r is not None for r in a)
                a = ST.seed_regions_cpu(ST.NumpyMasks(ms).full, groups, kept, np.zeros_like(ovl), sv, 2, H, W)       # exclusive = False
                regions_equal(self, a, self._gpu(ms).seed_regions(groups, kept, np.zeros_like(ovl), sv, 2))
        self.assertGreater(n_regions, 100)

    def test_erosion_and_boxes_on_random_masks_with_edges(self):
        rng = np.random.RandomState(0)
        n_none = n_some = 0
        for trial in range(60):
            m = np.zeros((3, H, W), bool)
            for i in range(3):
                for _ in range(rng.randint(0, 4)):
                    y, x = rng.randint(-20, H), rng.randint(-20, W)
                    m[i, max(y, 0):max(y, 0) + rng.randint(1, 120), max(x, 0):max(x, 0) + rng.randint(1, 160)] = True
                if trial % 7 == 0:
                    m[i] = True                                                   # full image: the border must not erode
                if trial % 11 == 0:
                    m[i] |= rng.rand(H, W) < 0.5                                    # speckle
            sv = (rng.rand(H, W) < 0.97).astype(np.uint8) if trial % 3 else np.ones((H, W), np.uint8)
            kept = [0, 1, 2]
            ovl = np.tril(np.ones((3, 3), bool), -1) if trial % 2 else np.zeros((3, 3), bool)
            groups = [[0], [1], [2], [0, 1, 2]]
            it = 1 + trial % 4
            a = ST.seed_regions_cpu(ST.NumpyMasks(m).full, groups, kept, ovl, sv, it, H, W)
            b = self._gpu(m).seed_regions(groups, kept, ovl, sv, it)
            regions_equal(self, a, b)
            n_none += sum(r is None for r in a)
            n_some += sum(r is not None for r in a)
        self.assertGreater(n_none, 5)
        self.assertGreater(n_some, 50)

    def test_stat_percentiles_equal_cpu(self):
        rng = np.random.RandomState(2)
        for trial in range(30):
            xyz = rng.randn(H // 4, W // 4, 3) * [1.0, 1.0, 3.0] + [0.0, 0.0, 4.0]
            if trial % 3 == 0:
                xyz = np.round(xyz * 8) / 8                                          # ties
            up = None if trial % 2 else np.array([0.0873, 0.0, 0.996])
            B = ST.gravity_basis(up)
            nb = int(rng.randint(1, 25))
            sel = np.zeros((nb, H // 4, W // 4), bool)
            for i in range(nb):
                if i % 4 == 0:
                    sel[i] = rng.rand(H // 4, W // 4) < rng.uniform(0.002, 0.9)
                else:
                    y, x = rng.randint(0, 90), rng.randint(0, 120)
                    sel[i, y:y + rng.randint(1, 30), x:x + rng.randint(1, 40)] = True
                if sel[i].sum() < 32:
                    sel[i, :6, :6] = True
            m = self._gpu(np.zeros((1, H, W), bool))
            a = ST.stat_percentiles_cpu(xyz, B, sel)
            b = m.stat_percentiles(xyz, B, sel)
            for x, y in zip(a, b):
                self.assertEqual(x.dtype, y.dtype)
                np.testing.assert_array_equal(x, y)

    def test_mask_stats_with_gpu_stat_equal_cpu(self):
        n_kept = 0
        for seed in range(12):
            for with_plane in (False, True):
                g, d, ms = random_frame(seed)
                core = mkcore(n_init=3, absorb=True)
                plane = ST.plane_from_tf(0.05, 0.0, 0.0, 0.99, 1.1) if with_plane else None
                xyz, ug, vg = core._grid_xyz(d, H, W)
                with np.errstate(invalid='ignore'):
                    valid = np.isfinite(xyz[..., 2]) & (xyz[..., 2] > ST.ZMIN) & (xyz[..., 2] < core.zmax)
                    if plane is not None:
                        valid &= (xyz @ plane.up + plane.t_z) >= core.ground_z_max
                mg = ST.NumpyMasks(ms).grid()
                a = ST.mask_stats(mg, valid, xyz, ug, vg, W, H, plane)
                b = ST.mask_stats(mg, valid, xyz, ug, vg, W, H, plane, self._gpu(ms).stat_percentiles)
                self.assertEqual(a[0], b[0])
                self.assertEqual((a[2], a[3]), (b[2], b[3]))
                for j in a[0]:
                    for key in a[1][j]:
                        np.testing.assert_array_equal(a[1][j][key], b[1][j][key])
                n_kept += len(a[0])
        self.assertGreater(n_kept, 20)

    def test_no_groups(self):
        m = np.zeros((2, H, W), bool)
        self.assertEqual(self._gpu(m).seed_regions([], [0, 1], np.zeros((2, 2), bool), np.ones((H, W), np.uint8), 2), [])


if __name__ == '__main__':
    unittest.main()
