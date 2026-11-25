"""
segtrack_gpu: the GPU twin of segtrack.NumpyMasks (torch). FastSAM masks stay on the GPU as a (M, H, W) bool tensor; only the stride-4 grid, the votes of the points and the seeding
crops reach the CPU. Kept apart from segtrack.py (numpy + OpenCV only, tested on a laptop) and from segfirst_node.py (needs rospy) so that it is unit-tested against the CPU path
on a machine with CUDA (test_segtrack_gpu.py).
"""
import numpy as np
import torch
import torch.nn.functional as F

import segtrack as ST


class TorchMasks:
    """FastSAM masks kept on the GPU (M, H, W) bool; only the stride-4 grid, the votes of the points and the seeding crops reach the CPU."""

    def __init__(self, data):
        self.m = data > 0.5
        self.n = int(self.m.shape[0])

    def grid(self):
        return self.m[:, ST.GRID_OFF::ST.GRID, ST.GRID_OFF::ST.GRID].cpu().numpy()

    def at(self, u, v):
        dev = self.m.device
        return self.m[:, torch.as_tensor(v, device=dev), torch.as_tensor(u, device=dev)].cpu().numpy()

    def full(self, j):
        return self.m[j].cpu().numpy()

    def stat_percentiles(self, xyz, B, sel):
        """Same contract and same bits as segtrack.stat_percentiles_cpu, all masks at once: the points of every mask (and their gravity-basis projection, computed on the CPU in
        float64 numpy like the per-mask loop did) are gathered on the GPU into one padded (nb, 6, Nmax) float64 tensor, sorted along the last axis (float64 order statistics
        need no arithmetic), and only the ranks np.percentile reads (and the two middle ranks of z) are copied back; numpy's own interpolation formula (ST.lerp_ranks) runs on those."""
        dev = self.m.device
        nb = sel.shape[0]
        selr = np.ascontiguousarray(sel.reshape(nb, -1))
        cnt = selr.sum(axis=1)                                                                         # (nb,) exact, CPU
        flat = xyz.reshape(-1, 3)
        Vt = torch.from_numpy(np.ascontiguousarray(np.concatenate([flat, flat @ B], axis=1))).to(dev)   # (hw, 6): xyz | xyz in the gravity basis
        pair = torch.nonzero(torch.from_numpy(selr).to(dev))                                           # (N, 2) (mask, cell), row-major: cells of a mask in raster order
        start = torch.as_tensor(np.cumsum(cnt) - cnt, device=dev)
        rank = torch.arange(pair.shape[0], device=dev) - start[pair[:, 0]]
        P = torch.full((nb, 6, int(cnt.max())), float('inf'), dtype=torch.float64, device=dev)
        P[pair[:, 0], :, rank] = Vt[pair[:, 1]]
        Ps = torch.sort(P, dim=2).values                                                               # padding (+inf) sorts last
        prev, nxt, gamma = ST.percentile_ranks(cnt)                                                    # (nb, 2) each
        bi = torch.arange(nb, device=dev)[:, None]
        ra = Ps[bi, :, torch.as_tensor(prev, device=dev)]                                              # (nb, 2, 6)
        rb = Ps[bi, :, torch.as_tensor(nxt, device=dev)]
        zi = torch.as_tensor(np.stack([(cnt - 1) // 2, cnt // 2], axis=1), device=dev)                 # the median's one (odd n) or two (even n) middle ranks of z
        rz = Ps[bi, 2, zi]                                                                             # (nb, 2)
        out = torch.cat([ra.reshape(nb, -1), rb.reshape(nb, -1), rz], dim=1).cpu().numpy()             # one copy back
        ra, rb, rz = out[:, :12].reshape(nb, 2, 6), out[:, 12:24].reshape(nb, 2, 6), out[:, 24:]
        res = ST.lerp_ranks(ra, rb, gamma[:, :, None])                                                 # (nb, 2, 6)
        z = (rz[:, 0] + rz[:, 1]) / 2.0                                                                 # np.median: mean of the middle one / two values
        return res[:, 0, :3], res[:, 1, :3], res[:, 0, 3:], res[:, 1, 3:], z

    def seed_regions(self, groups, kept, ovl, seed_valid, erode_it):
        """Same contract as segtrack.seed_regions_cpu, all groups in one batch on the GPU:
        exclusive masks = raw mask AND NOT (any overlapping outer raw mask) (one fp16 product: the overlap counts are exact integers <= K), track regions = union of
        their segments' exclusive masks AND seed_valid, erosion = min-pooling 5x5 `erode_it` times with the outside counted as 1 (cv2.erode's default border: it never erodes from
        outside the image), bounding boxes on the GPU; only the padded crops are copied to the CPU."""
        dev = self.m.device
        G, K = len(groups), len(kept)
        _, H, W = self.m.shape
        if G == 0:
            return []
        Fk = self.m[torch.as_tensor(kept, device=dev, dtype=torch.long)].reshape(K, -1)             # (K, HW) bool
        L = torch.as_tensor(np.asarray(ovl), device=dev).half()                                        # (K, K): [k, k2] k2 < k overlaps k
        outer = (L @ Fk.half()) > 0                                                                    # (K, HW): covered by an overlapping outer raw mask
        excl = Fk & ~outer
        A = torch.zeros((G, K), device=dev, dtype=torch.half)
        for g, ks in enumerate(groups):
            A[g, torch.as_tensor(list(ks), device=dev, dtype=torch.long)] = 1
        U = (A @ excl.half()) > 0                                                                      # (G, HW) union of the group's exclusive masks
        U &= torch.from_numpy(np.ascontiguousarray(seed_valid)).to(dev).reshape(1, -1).bool()
        x = U.reshape(G, 1, H, W).half()
        for _ in range(int(erode_it)):
            x = -F.max_pool2d(-x, kernel_size=ST.ERODE_K, stride=1, padding=ST.ERODE_K // 2)         # padding is -inf in the pooled -x: +inf for x, never erodes from outside
        er = (x.reshape(G, H, W) > 0.5)
        cols, rows = er.any(dim=1), er.any(dim=2)                                                      # (G, W), (G, H)
        iw, ih = torch.arange(W, device=dev), torch.arange(H, device=dev)
        big = 1 << 30
        x0 = torch.where(cols, iw, big).min(dim=1).values
        x1 = torch.where(cols, iw, -1).max(dim=1).values
        y0 = torch.where(rows, ih, big).min(dim=1).values
        y1 = torch.where(rows, ih, -1).max(dim=1).values
        box = torch.stack([x0, y0, x1, y1], dim=1).cpu().numpy()                                       # one small copy
        er8 = er.to(torch.uint8)
        out = []
        for g in range(G):
            bx0, by0, bx1, by1 = (int(v) for v in box[g])
            if bx1 < 0:                                                                                # empty region
                out.append(None)
                continue
            cx0, cy0, cx1, cy1 = max(bx0 - ST.SEED_PAD, 0), max(by0 - ST.SEED_PAD, 0), min(bx1 + 1 + ST.SEED_PAD, W), min(by1 + 1 + ST.SEED_PAD, H)
            out.append((cx0, cy0, er8[g, cy0:cy1, cx0:cx1].cpu().numpy()))
        return out
