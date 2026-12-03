"""
segtrack: ROS-free core of the segmentation-first front end (segfirst_node.py), 2026-11-25 prototype.
Plan: .planning/2026-11-25-segfirst/impl_plan.md (sections 2, 3.1-3.5). Numpy + OpenCV only, no ROS, no torch, so it is unit-tested on a laptop
(test_segtrack.py) and driven offline by segfirst_offline.py.

Identity lives on tracked feature points (every point carries a track id); FastSAM masks only vote.
  associate()        plurality of point votes per mask: claim / merge / split (union inside the depth band or birth) / birth
  TrackTable         ids (never reused), position offsets, last extents, death by detection age
  PointSet           labelled KLT points with a per-point ring buffer of fixed-frame positions
  velocity_vec()     masktrack's velocity (1), vectorised; equals MaskTrackNode._velocity (test T8)
  exclusive_partition()  outermost-first exclusive segmentation of the overlapping FastSAM masks (impl_plan section 12)
  absorb_target()    F2: unclaimed segment inside a confirmed track's inflated 3-D box and depth band -> united to that track instead of a birth
  SegFirstCore       one frame: KLT, mask statistics, exclusive partition, votes, association, detections, velocity, seeding

Constants of masktrack_node.py lines 68-80 are COPIED here (this module must not import rospy / torch); test_segtrack.py asserts that every one equals
the value in masktrack_node. ZMAX of masktrack (6.0, a range bug for the Arena) is NOT used: the depth range is umap_node/max_dist / depth_factor (zmax_from_params).
"""
import collections
import dataclasses
import time

import cv2
import numpy as np

import instsel as IS

# ---- masktrack_node constants (copied, asserted equal in test_segtrack T0) ----
MIN_MASK_VALID_PX = 500         # valid (in range, above ground) pixels a mask needs; segfirst_node ~min_mask_px overrides it (2026-12-02 tuning)
DEPTH_MARGIN = 0.3
ZMIN = 0.2
ERODE_K = 5
N_MIN, N_TARGET = 30, 45
FX_REF, ERODE_IT_REF, MIN_DIST_REF = 605.3289, 2, 6


def min_mask_px_for(fx):
    """MIN_MASK_VALID_PX is a pixel AREA set for the reference camera (fx = FX_REF); the same object covers (fx / FX_REF)^2 as many pixels on another
    camera, so the floor scales with the square of the focal length (erode_it and min_dist, lengths, scale linearly). 2026-12-02: Arena's fx 337 gave
    the fixed 500 px a 0.31 effective size, dropping a 0.3 m box beyond 2.7 m (.planning/2026-12-02-classagn/findings.md, mechanism 1)."""
    return max(1, int(round(MIN_MASK_VALID_PX * (fx / FX_REF) ** 2)))
FB_THRESH, WIN, LEVELS = 1.0, (21, 21), 3
W_DEFAULT, SPAN_FRAC, N_PUB_MIN, SIGMA_FLOOR = 0.3, 0.8, 10, 0.10
MAD_SCALE = 1.4826
KEEP_NO_MASK_S = 0.5
# ---- new in segfirst (plan 3.1, 3.2, 3.4) ----
V_MIN = 2                       # votes for a claim; tuned 2026-12-03 on the real dev bag (multi_3_occlusion, IDF1 0.654 -> 0.751 vs 3, replay reproduced; same rule as the baselines). 1 = one stray point claims
GRID, GRID_OFF = 4, 2           # stride-4 grid of pixel positions (GRID_OFF + GRID * i) for mask statistics
GROUND_Z_MAX = 0.10             # m above the ground plane (item C, = umap_node/ground_z_max)
MAX_V_EXTENT, MAX_H_EXTENT = 2.5, 2.0   # a mask taller / wider than this in the gravity frame is background (prior on movers; not tuned)
EXTENT_PCT = (5.0, 95.0)
EXTENT_FLOOR = 0.1              # m, the extractor's floor on box widths
HIST_K = 32                     # samples per point in the ring buffer
N_INIT = 3                      # plan section 14 (F1): claims (birth included) before a track is confirmed and may publish / coast (SORT min_hits, DeepSORT n_init = 3)
DIAG_MAX_PTS = 300              # diag only: points per mask used for the median depth and the 5-95 % centre / extent
EXCL_MIN_FRAC = 0.5             # plan section 12: a mask with < 50 % of its own pixels left after the outer masks took theirs was nested: dropped


def zmax_from_params(max_dist, depth_factor):
    """Depth range of the front end in metres: umap_node/max_dist / umap_node/depth_factor (7.0 Arena, 4.5 dev bag)."""
    return float(max_dist) / float(depth_factor)


# ------------------------------------------------------------------------------------------------- geometry
Plane = collections.namedtuple('Plane', 'up t_z')    # height above ground of a camera-frame point p: h = up . p + t_z  (udepth_thresh.h GroundPlane)


def plane_from_tf(qx, qy, qz, qw, tz, ground_z_offset=0.0):
    """Mirror of umap::udt::groundPlaneFromTf: ground<-camera quaternion and translation z. None if invalid."""
    n = np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if not (n > 1e-9) or not np.isfinite(n) or not np.isfinite(tz):
        return None
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    up = np.array([2.0 * (qx * qz - qw * qy), 2.0 * (qy * qz + qw * qx), 1.0 - 2.0 * (qx * qx + qy * qy)])
    return Plane(up, tz - ground_z_offset)


def ground_height(pts, plane):
    return pts @ plane.up + plane.t_z


def ground_keep(pts, plane, z_max=GROUND_Z_MAX):
    """bool per row of pts (n, 3) camera frame: finite and not ground (height >= z_max). plane None = nothing is ground."""
    ok = np.isfinite(pts).all(axis=1)
    if plane is None:
        return ok
    with np.errstate(invalid='ignore'):
        return ok & (ground_height(pts, plane) >= z_max)


def mask_geometry(pts):
    """(centre (3,), extent (3,)) in the camera optical frame of the kept mask pixels pts (n, 3): per axis the 5-95 % range, extent floored at 0.1 m,
    centre = midpoint of the range. extent = (optical x, y, z) = (width, height, thickness) of BoundingBoxes3D."""
    lo, hi = np.percentile(pts, EXTENT_PCT, axis=0)
    return 0.5 * (lo + hi), np.maximum(hi - lo, EXTENT_FLOOR)


def gravity_basis(up):
    """(3, 3) matrix whose columns are the gravity-aligned basis (horizontal 1, horizontal 2, up) built from the camera-frame up vector (None: a level camera, y down)."""
    if up is None:
        up = np.array([0.0, -1.0, 0.0])
    up = np.asarray(up, float)
    up = up / np.linalg.norm(up)
    x = np.array([1.0, 0.0, 0.0])
    e1 = x - (x @ up) * up
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    return np.stack([e1, e2, up], axis=1)


def gravity_extent(pts, up):
    """(horizontal 1, horizontal 2, vertical) 5-95 % ranges of pts (n, 3) in a gravity-aligned basis built from the camera-frame up vector.
    Without a plane (up None) the optical axes are used with y as vertical (a level camera)."""
    B = gravity_basis(up)
    lo, hi = np.percentile(pts @ B, EXTENT_PCT, axis=0)
    return hi - lo


def size_ok(ext_g, max_h=MAX_H_EXTENT, max_v=MAX_V_EXTENT):
    """False (= background: wall, rack, structure) when the vertical extent exceeds max_v or the larger horizontal extent exceeds max_h."""
    return bool(ext_g[2] <= max_v and max(ext_g[0], ext_g[1]) <= max_h)


def keep_mask(pts, stride=GRID, plane=None, min_px=None):
    """The background filters of plan 3.4 for one mask. pts = lifted grid pixels of the mask AFTER range cut and ground removal (n, 3).
    Returns (reason, centre, extent): reason 'ok' | 'few_px' | 'size'."""
    if min_px is None: min_px = MIN_MASK_VALID_PX
    if len(pts) * stride * stride < min_px:
        return 'few_px', None, None
    if not size_ok(gravity_extent(pts, None if plane is None else plane.up)):
        return 'size', None, None
    c, e = mask_geometry(pts)
    return 'ok', c, e


_Q = np.true_divide(np.array(EXTENT_PCT), 100)      # the fractions np.percentile(…, EXTENT_PCT) works with


def percentile_ranks(n):
    """For counts n (nb,) >= 2: the ranks (previous, next) (nb, 2) and the weight gamma (nb, 2) that np.percentile(x, EXTENT_PCT) (method 'linear') uses on n sorted values:
    virtual = (n - 1) * q, previous = floor(virtual), next = previous + 1, gamma = virtual - previous. Valid while virtual < n - 1 (always for q < 100 and n >= 2)."""
    virtual = (np.asarray(n)[:, None] - 1) * _Q[None, :]
    prev = np.floor(virtual)
    return prev.astype(np.int64), prev.astype(np.int64) + 1, virtual - prev


def lerp_ranks(a, b, gamma):
    """numpy's `_lerp` (np.percentile's interpolation, the t >= 0.5 branch included) on the two ranks' values a, b and the weight t = gamma, elementwise in float64."""
    diff_b_a = np.subtract(b, a)
    out = np.add(a, diff_b_a * gamma)
    np.subtract(b, diff_b_a * (1 - gamma), out=out, where=gamma >= 0.5)
    return out


def stat_percentiles_cpu(xyz, B, sel):
    """The order statistics of the mask statistics per mask, exactly as the former per-mask loop: sel (nb, h, w) bool on the stride-GRID grid, xyz (h, w, 3), B the gravity basis.
    Returns (lo, hi, glo, ghi) each (nb, 3) = the EXTENT_PCT percentiles of the points and of the points in the gravity basis (float64, np.percentile), z (nb,) = median depth."""
    nb = sel.shape[0]
    lo, hi, glo, ghi = (np.zeros((nb, 3)) for _ in range(4))
    z = np.zeros(nb)
    for i in range(nb):
        pts = xyz[sel[i]]
        lo[i], hi[i] = np.percentile(pts, EXTENT_PCT, axis=0)
        glo[i], ghi[i] = np.percentile(pts @ B, EXTENT_PCT, axis=0)
        z[i] = float(np.median(pts[:, 2]))
    return lo, hi, glo, ghi, z


def mask_stats(mg, valid, xyz, ug, vg, Wd, H, plane, stat=stat_percentiles_cpu):
    """Per raw mask: range cut, ground removal, background filters (plan 3.4) on the stride-GRID grid. mg (M, h, w) bool grid masks; valid (h, w) bool range / ground map;
    xyz (h, w, 3) lifted grid. The pixel counts and the bounding boxes are computed for all masks at once; the order statistics (percentiles, median, in float64) come from
    stat(xyz, B, sel (nb, h, w)) (CPU numpy, or the GPU's sort + numpy's own interpolation formula: bit-identical, test_segtrack_gpu), so every value equals the former per-mask
    loop's bit for bit (test_segtrack MaskStatsIdentity).
    Returns (kept raw indices ascending, kinfo {j: dict(sel, pts, centre, extent, z, px, box)}, n_rg = masks with >= MIN_MASK_VALID_PX valid pixels, reason per mask)."""
    M = mg.shape[0]
    reason_of = ['few_px'] * M
    kept, kinfo = [], {}
    if M == 0:
        return kept, kinfo, 0, reason_of
    sel_all = mg & valid[None]
    cnt = sel_all.reshape(M, -1).sum(axis=1)
    big = np.nonzero(cnt * GRID * GRID >= MIN_MASK_VALID_PX)[0]
    if len(big):
        B = gravity_basis(None if plane is None else plane.up)
        lo, hi, glo, ghi, zmed = stat(xyz, B, sel_all[big])
        for i, j in enumerate(big):
            j = int(j)
            if not size_ok(ghi[i] - glo[i]):
                reason_of[j] = 'size'
                continue
            reason_of[j] = 'ok'
            pts = xyz[sel_all[j]]
            kinfo[j] = dict(sel=sel_all[j], pts=pts, centre=0.5 * (lo[i] + hi[i]), extent=np.maximum(hi[i] - lo[i], EXTENT_FLOOR), z=float(zmed[i]), px=len(pts) * GRID * GRID)
            kept.append(j)
    if kept:
        sub = sel_all[kept]
        cols, rws = sub.any(axis=1), sub.any(axis=2)         # (n, w), (n, h)
        u0, u1 = cols.argmax(axis=1), cols.shape[1] - 1 - cols[:, ::-1].argmax(axis=1)
        v0, v1 = rws.argmax(axis=1), rws.shape[1] - 1 - rws[:, ::-1].argmax(axis=1)
        for i, j in enumerate(kept):
            kinfo[j]['box'] = (max(int(ug[u0[i]]) - GRID // 2, 0), max(int(vg[v0[i]]) - GRID // 2, 0), min(int(ug[u1[i]]) + GRID // 2, Wd), min(int(vg[v1[i]]) + GRID // 2, H))
    return kept, kinfo, len(big), reason_of


# ------------------------------------------------------------------------------------------------- exclusive partition (plan section 12)
def exclusive_partition(sels, areas, min_px=None, min_frac=EXCL_MIN_FRAC, px_per_cell=GRID * GRID):
    """Turn overlapping proposals into an exclusive segmentation, outermost first (the order of overlap resolution of Kirillov et al., CVPR 2019).
    sels: list of (h, w) bool arrays on the stride-GRID grid (the kept mask pixels: valid range, not ground); areas: their pixel areas (n_cells * px_per_cell).
    Order: area descending, ties by index. Each mask gets the cells not yet taken; a mask whose remaining pixels are < min_px or < min_frac of its own
    area is DROPPED and takes nothing (it was nested in outer masks). Returns (order, rem): `order` = indices of the surviving segments, outermost
    first; rem[j] = the exclusive cells of segment j."""
    if min_px is None: min_px = MIN_MASK_VALID_PX
    idx = sorted(range(len(sels)), key=lambda j: (-areas[j], j))
    taken = None
    order, rem = [], {}
    for j in idx:
        r = sels[j] if taken is None else (sels[j] & ~taken)
        n = int(r.sum()) * px_per_cell
        if n < min_px or n < min_frac * areas[j]:
            continue
        taken = sels[j].copy() if taken is None else (taken | sels[j])
        order.append(j)
        rem[j] = r
    return order, rem


# ------------------------------------------------------------------------------------------------- association
@dataclasses.dataclass
class Assoc:
    primary: dict          # tid -> index of its primary mask
    unions: dict           # tid -> [indices of masks united with the primary]
    births: list           # mask indices without a claim -> new track
    split_births: list     # (mask index, parent tid): secondary mask outside the parent's depth band -> new track, parent's points inside it are relabelled
    merges: dict           # mask index -> [tids with >= V_MIN votes]
    nomask: set            # tids involved in a merge: no mask this frame
    ignored: list          # masks whose claimant is merge-involved: neither claimed nor born
    v_top: np.ndarray      # per mask: top votes and second votes (logging)
    v_second: np.ndarray


def associate(votes, tids, mask_z, mask_th, v_min=None, margin=DEPTH_MARGIN):
    """Point-vote association (plan 3.1). votes (M, T) int: surviving labelled points of track tids[t] inside mask j; mask_z / mask_th (M,): median depth and
    thickness (optical z extent) of each mask, for the depth-band union rule."""
    if v_min is None: v_min = V_MIN
    votes = np.asarray(votes)
    M = votes.shape[0]
    T = votes.shape[1] if votes.ndim == 2 else 0
    v_top, v_sec = np.zeros(M, int), np.zeros(M, int)
    merges, claim = {}, {}
    for j in range(M):
        if T == 0:
            continue
        order = np.argsort(-votes[j], kind='stable')
        v_top[j] = votes[j, order[0]]
        v_sec[j] = votes[j, order[1]] if T > 1 else 0
        if v_top[j] >= v_min:
            if v_sec[j] >= v_min:
                merges[j] = [int(tids[t]) for t in np.nonzero(votes[j] >= v_min)[0]]
            else:
                claim[j] = int(tids[order[0]])
    nomask = {t for ts in merges.values() for t in ts}
    primary, unions, split_births, ignored = {}, {}, [], []
    by_owner = collections.defaultdict(list)
    for j, t in claim.items():
        if t in nomask:
            ignored.append(j)
        else:
            by_owner[t].append(j)
    col = {int(t): i for i, t in enumerate(tids)}
    for t, js in by_owner.items():
        js = sorted(js, key=lambda j: (-votes[j, col[t]], j))
        p = js[0]
        primary[t], unions[t] = p, []
        lo, hi = mask_z[p] - mask_th[p] / 2 - margin, mask_z[p] + mask_th[p] / 2 + margin
        for j in js[1:]:
            if lo <= mask_z[j] <= hi:
                unions[t].append(j)
            else:
                split_births.append((j, t))
    births = [j for j in range(M) if j not in claim and j not in merges]
    return Assoc(primary, unions, births, split_births, merges, nomask, sorted(ignored), v_top, v_sec)


def absorb_target(seg_centre, seg_z, cands, margin=DEPTH_MARGIN):
    """F2 (plan section 14). An unclaimed segment (3-D centre seg_centre (3,), median depth seg_z) is absorbed by the CONFIRMED track whose current 3-D box,
    inflated by `margin` on every axis, contains the centre, and whose depth band (z_ref +- thickness / 2 +- margin, masktrack's band rule) contains seg_z.
    cands: list of (tid, centre (3,), extent (3,), z_ref, thickness). Returns the tid, ties (a segment inside two boxes) to the smallest normalised offset, or None."""
    best, bs = None, np.inf
    for tid, c, e, z_ref, th in cands:
        half = np.asarray(e, float) / 2 + margin
        off = np.abs(np.asarray(seg_centre, float) - np.asarray(c, float))
        if not (off <= half).all():
            continue
        if not (z_ref - th / 2 - margin <= seg_z <= z_ref + th / 2 + margin):
            continue
        sc = float((off / half).max())
        if sc < bs:
            best, bs = int(tid), sc
    return best


# ------------------------------------------------------------------------------------------------- track table
class Track:
    __slots__ = ('tid', 'born', 'last_det', 'offset', 'extent', 'box', 'med2d', 'has_extent', 'n_claims', 'confirmed')

    def __init__(self, tid, stamp, confirmed=True):
        self.tid, self.born, self.last_det = tid, stamp, stamp      # last_det of a tentative track = its last claim (it publishes nothing)
        self.n_claims = 1                                           # claimed by a mask in this many frames, the birth included
        self.confirmed = confirmed
        self.offset = np.zeros(3)
        self.extent = None
        self.box = None          # (x0, y0, x1, y1) at the last masked frame
        self.med2d = None        # median pixel position of the track's points at that frame
        self.has_extent = False


class TrackTable:
    def __init__(self):
        self.tracks = {}
        self.next_id = 0

    def new_id(self):
        t = self.next_id
        self.next_id += 1
        return t

    def birth(self, stamp, confirmed=True):
        tid = self.new_id()
        self.tracks[tid] = Track(tid, stamp, confirmed)
        return tid

    def claim(self, tid, stamp, n_init=N_INIT):
        """A mask claimed track tid in this frame (F1). Counts the claim; a tentative track is confirmed at n_init claims. Returns True when it was confirmed now."""
        tr = self.tracks[tid]
        tr.n_claims += 1
        if not tr.confirmed:
            tr.last_det = stamp
            if tr.n_claims >= n_init:
                tr.confirmed = True
                return True
        return False

    def set_mask_reading(self, tid, centre, extent, pts_median, box=None, med2d=None):
        """Store the extent, box and the offset (mask centre - points median, camera frame) of a masked frame."""
        tr = self.tracks[tid]
        tr.extent = np.asarray(extent, float).copy()
        tr.has_extent = True
        if pts_median is not None:
            tr.offset = np.asarray(centre, float) - np.asarray(pts_median, float)
        if box is not None:
            tr.box, tr.med2d = tuple(box), (None if med2d is None else np.asarray(med2d, float).copy())

    def detect_without_mask(self, tid, n_pts, pts_median, n_pub_min=N_PUB_MIN):
        """Maskless frame: (centre, extent) = (points median + carried offset, last extent) if >= n_pub_min labelled points, else None."""
        tr = self.tracks[tid]
        if n_pts < n_pub_min or pts_median is None or not tr.has_extent:
            return None
        return np.asarray(pts_median, float) + tr.offset, tr.extent.copy()

    def mark_detection(self, tid, stamp):
        self.tracks[tid].last_det = stamp

    def reap(self, stamp, max_age):
        """Remove and return the tids that published no detection for max_age seconds (the coarse tracker's death rule). Ids are never reused."""
        dead = [t for t, tr in self.tracks.items() if stamp - tr.last_det > max_age]
        for t in dead:
            del self.tracks[t]
        return dead


# ------------------------------------------------------------------------------------------------- points
class PointSet:
    """Labelled KLT points. pts (P, 2) pixel; tid (P,); last_own (P,) last stamp inside the point's OWN track's mask; pc (P, 3) camera-frame position now;
    stamps (P, K) / pos (P, K, 3): ring buffer, newest sample in the last column, NaN-padded on the left; pos = fixed-frame positions."""

    def __init__(self, K=HIST_K):
        self.K = K
        self._empty()

    def _empty(self):
        K = self.K
        self.pts = np.zeros((0, 2), np.float32)
        self.tid = np.zeros(0, np.int64)
        self.last_own = np.zeros(0)
        self.pc = np.zeros((0, 3))
        self.stamps = np.zeros((0, K))
        self.pos = np.zeros((0, K, 3))

    def __len__(self):
        return len(self.pts)

    def keep(self, ok):
        ok = np.asarray(ok, bool)
        self.pts, self.tid, self.last_own, self.pc = self.pts[ok], self.tid[ok], self.last_own[ok], self.pc[ok]
        self.stamps, self.pos = self.stamps[ok], self.pos[ok]

    def advance(self, ok, p1, lifted_cam, fixed_pos, stamp):
        """KLT step: keep rows ok, move them to p1, append one sample (stamp, fixed_pos) to every kept row."""
        self.keep(ok)
        self.pts = p1[ok].astype(np.float32)
        self.pc = lifted_cam[ok]
        self.stamps[:, :-1] = self.stamps[:, 1:].copy()
        self.pos[:, :-1] = self.pos[:, 1:].copy()
        self.stamps[:, -1] = stamp
        self.pos[:, -1] = fixed_pos[ok]

    def trim(self, stamp, t_hist):
        """masktrack: pop the oldest sample while more than 2 remain and it is older than t_hist (the newest two columns are never trimmed)."""
        old = np.isfinite(self.stamps) & ((stamp - self.stamps) > t_hist)
        old[:, -2:] = False
        self.stamps[old] = np.nan

    def add(self, pts, tids, pc, fixed_pos, stamp):
        n = len(pts)
        if not n:
            return
        st = np.full((n, self.K), np.nan)
        st[:, -1] = stamp
        ps = np.full((n, self.K, 3), np.nan)
        ps[:, -1] = fixed_pos
        self.pts = np.vstack([self.pts, np.asarray(pts, np.float32).reshape(-1, 2)])
        self.tid = np.concatenate([self.tid, np.asarray(tids, np.int64)])
        self.last_own = np.concatenate([self.last_own, np.full(n, stamp)])
        self.pc = np.vstack([self.pc, pc])
        self.stamps = np.vstack([self.stamps, st])
        self.pos = np.concatenate([self.pos, ps])


def velocity_vec(stamps, pos, stamp, W=W_DEFAULT, R=None, span_frac=SPAN_FRAC, sigma_floor=SIGMA_FLOOR):
    """Velocity (1) of one track from the ring buffers (rows = its points), vectorised; the arithmetic of MaskTrackNode._velocity:
    per point with a newest sample at `stamp`, the reference sample is the one closest to stamp - W among those at least span_frac * W old;
    v = (newest - reference) / dt; median over points, Sigma = diag(1.4826^2 MAD^2 / n + sigma_floor^2). Returns (n, v, Sigma) in the frame of pos,
    rotated by R (3, 3) if given; (0, None, None) when no point has a chain."""
    if len(stamps) == 0:
        return 0, None, None
    with np.errstate(invalid='ignore'):
        age = stamp - stamps
        cand = np.isfinite(stamps) & (age >= span_frac * W - 1e-9)
        dist = np.where(cand, np.abs(stamps - (stamp - W)), np.inf)
        has = cand.any(axis=1) & (np.abs(stamps[:, -1] - stamp) <= 1e-6)
    rows = np.nonzero(has)[0]
    n = len(rows)
    if n == 0:
        return 0, None, None
    j = np.argmin(dist[rows], axis=1)
    dt = stamp - stamps[rows, j]
    vs = (pos[rows, -1] - pos[rows, j]) / dt[:, None]
    med = np.median(vs, axis=0)
    mad = np.median(np.abs(vs - med), axis=0)
    var = (MAD_SCALE ** 2) * mad ** 2 / n + sigma_floor ** 2
    S = np.diag(var)
    if R is not None:
        return n, R @ med, R @ S @ R.T
    return n, med, S


SEED_PAD = 8                    # px around the eroded seeding region that the corner search sees


def segment_overlap(sels):
    """(K, K) bool, [k, k2] = segment k2 < k overlaps segment k on the stride-GRID grid (sels: the K segments' (h, w) bool grid masks, outermost first). Strictly lower triangular.
    One float32 product: the counts are exact integers."""
    K = len(sels)
    if K == 0:
        return np.zeros((0, 0), bool)
    S = np.stack(sels).reshape(K, -1).astype(np.float32)
    return np.tril((S @ S.T) > 0, -1)


def seed_regions_cpu(full, groups, kept, ovl, seed_valid, erode_it, H, W):
    """Seeding regions on the CPU (the reference of the GPU path). full(j): (H, W) bool / uint8 raw mask j; groups: per track the segment positions ks (in `kept`);
    ovl: segment_overlap of the kept segments; seed_valid (H, W) uint8. A segment's exclusive mask = its raw mask minus the raw masks of the outer overlapping segments;
    a track's region = union of its segments' exclusive masks AND seed_valid, eroded (5x5, erode_it iterations). Per group None (empty) or (x0, y0, crop uint8): the crop of the
    eroded region to its bounding box padded by SEED_PAD."""
    fc, ec = {}, {}

    def raw(j):
        f = fc.get(j)
        if f is None:
            f = fc[j] = np.asarray(full(j)).astype(np.uint8)
        return f

    def excl(k):
        e = ec.get(k)
        if e is None:
            e = raw(kept[k]).copy()
            for k2 in np.nonzero(ovl[k])[0]:
                e &= 1 - raw(kept[int(k2)])
            ec[k] = e
        return e

    out = []
    for ks in groups:
        m = np.zeros((H, W), np.uint8)
        for k in ks:
            m |= excl(k)
        m &= seed_valid
        er = cv2.erode(m, np.ones((ERODE_K, ERODE_K), np.uint8), iterations=erode_it)
        bx, by, bw, bh = cv2.boundingRect(er)             # the box of the non-zero pixels (= min / max of np.nonzero(er))
        if not bw:
            out.append(None)
            continue
        y0, y1, x0, x1 = max(by - SEED_PAD, 0), min(by + bh + SEED_PAD, H), max(bx - SEED_PAD, 0), min(bx + bw + SEED_PAD, W)
        out.append((x0, y0, er[y0:y1, x0:x1]))
    return out


# ------------------------------------------------------------------------------------------------- masks (numpy; the node has a GPU twin)
class NumpyMasks:
    """FastSAM masks as a (M, H, W) bool array on the CPU. The node's TorchMasks has the same interface and keeps the masks on the GPU."""

    def __init__(self, m):
        self.m = m
        self.n = len(m)

    def grid(self):
        return np.asarray(self.m[:, GRID_OFF::GRID, GRID_OFF::GRID])

    def at(self, u, v):
        return np.asarray(self.m[:, v, u])

    def full(self, j):
        return np.asarray(self.m[j])

    stat_percentiles = staticmethod(stat_percentiles_cpu)

    def seed_regions(self, groups, kept, ovl, seed_valid, erode_it):
        H, W = self.m.shape[1:]
        return seed_regions_cpu(self.full, groups, kept, ovl, seed_valid, erode_it, H, W)


# ------------------------------------------------------------------------------------------------- one frame
@dataclasses.dataclass
class Det:
    tid: int
    has_mask: bool
    masks: list            # raw mask indices (primary + united) when has_mask
    centre: np.ndarray     # camera optical frame
    extent: np.ndarray     # (x, y, z) ranges = width, height, thickness
    box: tuple             # (x, y, w, h) pixels
    shift: tuple           # maskless: pixel shift of the points' median since the last masked frame
    n_pts: int
    n_in: int
    mask_px: int
    centre_src: str        # 'mask' | 'points'
    event: str


def segments(pr, masks, exclusive=True, want_viz=False):
    """Steps 2 and 2b of a frame (moved out of SegFirstCore.post unchanged, 2026-12-02, so the box-tracker ablation uses the same segments).
    2: mask statistics on the stride-4 grid (range cut, ground removal, background filters); 2b: exclusive partition, outermost first (plan section 12):
    only the surviving segments vote, seed, claim and birth. Writes n_masks_raw, n_after_range_ground, n_after_size, ms_stats, n_nested_dropped, n_segments,
    ms_part into pr.fr. Returns (mg, kept, kinfo, kept_pre, dg_reason, vz_sel); vz_sel only when want_viz, else None."""
    xyz, ug, vg, dg, valid, plane, H, Wd, fr = pr.xyz, pr.ug, pr.vg, pr.dg, pr.valid, pr.plane, pr.H, pr.Wd, pr.fr
    fr['n_masks_raw'] = masks.n
    vz_sel = None
    t_s = time.time()
    mg = masks.grid() if masks.n else np.zeros((0,) + dg.shape, bool)
    kept, kinfo, n_rg, dg_reason = mask_stats(mg, valid, xyz, ug, vg, Wd, H, plane, getattr(masks, 'stat_percentiles', stat_percentiles_cpu))
    fr.update(n_after_range_ground=n_rg, n_after_size=len(kept))
    fr['ms_stats'] = 1000 * (time.time() - t_s)
    t_p = time.time()
    kept_pre = list(kept)
    if exclusive and kept:
        order, rem = exclusive_partition([kinfo[j]['sel'] for j in kept], [kinfo[j]['px'] for j in kept])
        fr['n_nested_dropped'] = len(kept) - len(order)
        if want_viz:
            vz_sel = [rem[o] for o in order]             # the exclusive cells of each surviving segment, outermost first
        kept = [kept[i] for i in order]                  # outermost first
        for r_, j in enumerate(kept):
            ki = kinfo[j]
            rm = rem[order[r_]]
            if int(rm.sum()) != int(ki['sel'].sum()):    # part of the mask was taken by an outer one: geometry from the remaining pixels only
                pts = xyz[rm]
                iu = np.nonzero(rm.any(axis=0))[0]
                iv = np.nonzero(rm.any(axis=1))[0]
                ki.update(pts=pts, px=len(pts) * GRID * GRID, z=float(np.median(pts[:, 2])),
                          box=(max(ug[iu[0]] - GRID // 2, 0), max(vg[iv[0]] - GRID // 2, 0), min(ug[iu[-1]] + GRID // 2, Wd), min(vg[iv[-1]] + GRID // 2, H)))
                ki['centre'], ki['extent'] = mask_geometry(pts)
    else:
        fr['n_nested_dropped'] = 0
    if want_viz and vz_sel is None:
        vz_sel = [kinfo[j]['sel'] for j in kept]
    fr['n_segments'] = len(kept)
    fr['ms_part'] = 1000 * (time.time() - t_p)
    return mg, kept, kinfo, kept_pre, dg_reason, vz_sel


@dataclasses.dataclass
class FrameOut:
    stamp: float
    dets: list
    readings: dict         # tid -> (v_fixed (3,), Sigma_fixed (3, 3), n)   (only n >= n_pub_min)
    rows: list             # per-track event rows (dicts), for segfirst_tracks.csv
    frame: dict            # per-frame counts and ms, for segfirst_frame.csv
    dead: list
    segs: list = None      # [(raw mask index, lifted grid pixels (n, 3) of the segment)] outermost first (analysis only)
    absorbs: list = None   # F2: per absorbed segment {stamp, tid, x, y, z, mask_px} (camera-frame centre of the segment)
    diag_job: object = None     # only when core.diag: DiagJob; .compute() -> (rows, labels): one dict per raw FastSAM mask (DIAG_COLS) = the fate of every mask, and
                                # (smallest-covering raw index + 1, largest-covering raw index + 1) uint8 label maps on the stride-4 grid (0 = no mask). Link-1 diagnosis, 2026-11-25
    viz: dict = None       # only when core.want_viz was set for this frame (segviz.draw_viz input): exclusive segment grids with their track ids, points, dropped points, track states


class Pre:
    """What SegFirstCore.pre() hands to post(): the frame's inputs and the mask-independent results."""
    __slots__ = ('t0', 'stamp', 'gray', 'd', 'T_fc', 'plane', 'H', 'Wd', 'fr', 'vz_fail', 'xyz', 'ug', 'vg', 'dg', 'valid', 'seed_valid')

    def __init__(self, *a):
        for k, v in zip(self.__slots__, a):
            setattr(self, k, v)


class SegFirstCore:
    def __init__(self, fx, fy, cx, cy, zmax, W=W_DEFAULT, max_track_age=0.7, n_pub_min=N_PUB_MIN, sigma_floor=SIGMA_FLOOR, erode_it=None, min_dist=None,
                 seed_quality=0.001, ground_z_max=GROUND_Z_MAX, exclusive=True, n_init=N_INIT, absorb=True, diag=False):
        self.n_init = int(n_init)       # F1: n_init = 1 is the pre-F1 behaviour (a track publishes from its birth frame)
        self.absorb = bool(absorb)      # F2: fragment absorption at birth
        self.exclusive = exclusive      # plan section 12 (default on); False = run1 of the smoke (overlapping masks vote, seed, claim and birth)
        self.fx, self.fy, self.cx, self.cy, self.zmax = fx, fy, cx, cy, zmax
        self.W, self.max_age, self.n_pub_min, self.sigma_floor = W, max_track_age, n_pub_min, sigma_floor
        scale = fx / FX_REF
        self.erode_it = int(erode_it if erode_it is not None else max(1, int(round(ERODE_IT_REF * scale))))
        self.min_dist = int(min_dist if min_dist is not None else max(1, int(round(MIN_DIST_REF * scale))))
        self.seed_quality, self.ground_z_max = seed_quality, ground_z_max
        self.table = TrackTable()
        self.ps = PointSet()
        self.prev_gray = None
        self.last_mask_box = {}
        self._grid_cache = None
        self.diag = bool(diag)          # link-1 diagnostic dump (DIAG_COLS rows + label maps in FrameOut); False = no extra work, outputs unchanged
        self.want_viz = False           # debug image: set by the caller for the frames that will be drawn; False = no extra work and no extra copies

    # ---- helpers
    def _grid_xyz(self, d, H, W):
        if self._grid_cache is None or self._grid_cache[0] != (H, W):
            us = np.arange(GRID_OFF, W, GRID)
            vs = np.arange(GRID_OFF, H, GRID)
            self._grid_cache = ((H, W), us, vs, ((us - self.cx) / self.fx)[None, :], ((vs - self.cy) / self.fy)[:, None])
        _, us, vs, xn, yn = self._grid_cache
        z = d[GRID_OFF::GRID, GRID_OFF::GRID].astype(np.float64)
        return np.stack([xn * z, yn * z, z], axis=-1), us, vs

    def _inside_own(self, inm, tid_masks):
        """bool per point: inside a mask of its own track (inm (Mk, P) over kept masks; tid_masks tid -> kept-mask rows)."""
        own = np.zeros(len(self.ps), bool)
        for t, rows in tid_masks.items():
            sel = self.ps.tid == t
            if sel.any():
                own[sel] = inm[rows][:, sel].any(axis=0)
        return own

    # ---- the frame: pre (everything that does not need the FastSAM masks) + post (the rest). The node runs pre while stage 1 still computes the masks.
    def pre(self, stamp, gray, d, T_fc, plane):
        """Mask-independent part of a frame: step 1 (KLT of the labelled points, forward-backward check, lift, advance / keep / trim: the only state it changes is
        the point set and prev_gray), the stride-4 xyz grid and range / ground `valid` map of step 2, and the full-resolution seed_valid map of step 7.
        gray (H, W) uint8; d (H, W) float32 metres; T_fc = (R, t) fixed <- camera at stamp or None; plane: Plane or None. Returns a Pre for post()."""
        t0 = time.time()
        H, Wd = gray.shape
        ps = self.ps
        fr = dict(stamp=stamp)
        vz_fail = None

        # 1. KLT of the labelled points (masktrack_node.py:443-475), tid carried along
        t_k = time.time()
        if len(ps) and self.prev_gray is not None:
            p0 = ps.pts.reshape(-1, 1, 2)
            p1, s1, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, p0, None, winSize=WIN, maxLevel=LEVELS)
            p0b, s2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev_gray, p1, None, winSize=WIN, maxLevel=LEVELS)
            fb = np.linalg.norm((p0b - p0).reshape(-1, 2), axis=1)
            p1 = p1.reshape(-1, 2)
            ok = (s1.ravel() == 1) & (s2.ravel() == 1) & (fb < FB_THRESH)
            lifted = np.full((len(ok), 3), np.nan)
            ii = np.where(ok)[0]
            lifted[ii] = IS.lift_points(d, p1[ii], self.cx, self.cy, self.fx, self.fy, ZMIN, self.zmax)
            ok &= np.isfinite(lifted[:, 2])
            if T_fc is None:
                ok &= False
                fixed = np.zeros_like(lifted)
            else:
                fixed = lifted @ T_fc[0].T + T_fc[1]
            if self.want_viz:
                vz_fail = (p0.reshape(-1, 2)[~ok].copy(), ps.tid[~ok].copy())   # lost this frame: KLT / forward-backward / no valid depth; drawn at the previous position
            ps.advance(ok, p1, lifted, fixed, stamp)
        elif len(ps):
            ps.keep(np.zeros(len(ps), bool))
        if len(ps):
            ps.keep(stamp - ps.last_own <= KEEP_NO_MASK_S)
        ps.trim(stamp, self.W + 0.15)
        self.prev_gray = gray
        fr['ms_klt'] = 1000 * (time.time() - t_k)

        # 2 (mask-independent half): the lifted stride-4 grid and the range / ground map
        xyz, ug, vg = self._grid_xyz(d, H, Wd)
        dg = xyz[..., 2]
        with np.errstate(invalid='ignore'):
            valid = np.isfinite(dg) & (dg > ZMIN) & (dg < self.zmax)
        if plane is not None:
            with np.errstate(invalid='ignore'):
                valid &= (xyz @ plane.up + plane.t_z) >= self.ground_z_max
        seed_valid = self._seed_valid(d, plane)            # step 7's region, full resolution
        fr['ms_pre'] = 1000 * (time.time() - t0)
        return Pre(t0, stamp, gray, d, T_fc, plane, H, Wd, fr, vz_fail, xyz, ug, vg, dg, valid, seed_valid)

    def process(self, stamp, gray, d, masks, T_fc, plane, conf=None):
        """pre() then post() in one call (offline driver, tests)."""
        return self.post(self.pre(stamp, gray, d, T_fc, plane), masks, conf)

    def post(self, pr, masks, conf=None):
        """The rest of a frame, from the masks on. pr: the Pre of this frame's pre(); masks: NumpyMasks-like; conf: (M,) FastSAM confidences, only logged when self.diag.
        Returns FrameOut."""
        t0 = pr.t0
        stamp, gray, d, T_fc, plane, H, Wd = pr.stamp, pr.gray, pr.d, pr.T_fc, pr.plane, pr.H, pr.Wd
        xyz, ug, vg, dg, valid = pr.xyz, pr.ug, pr.vg, pr.dg, pr.valid
        ps, table = self.ps, self.table
        rows, dets = [], []
        fr = pr.fr
        vz_fail = pr.vz_fail

        # 2 + 2b. mask statistics and the exclusive partition (shared with the box-tracker ablation, boxtrack.py)
        mg, kept, kinfo, kept_pre, dg_reason, vz_sel = segments(pr, masks, self.exclusive, self.want_viz)
        if self.diag:
            dg_nested = {j for j in kept_pre if j not in kept}

        # 3. votes
        t_a = time.time()
        Mk, P = len(kept), len(ps)
        if P:
            ui = np.clip(np.round(ps.pts[:, 0]).astype(int), 0, Wd - 1)
            vi = np.clip(np.round(ps.pts[:, 1]).astype(int), 0, H - 1)
            inimg = (ps.pts[:, 0] >= 0) & (ps.pts[:, 0] < Wd) & (ps.pts[:, 1] >= 0) & (ps.pts[:, 1] < H)
            allin = masks.at(ui, vi) if masks.n else np.zeros((0, P), bool)
            inm = allin[kept] & inimg[None, :] if Mk else np.zeros((0, P), bool)
            if self.exclusive and Mk > 1:                # a point votes for the outermost segment that contains it
                anyin = inm.any(axis=0)
                first = inm.argmax(axis=0)
                inm = np.zeros_like(inm)
                inm[first[anyin], np.nonzero(anyin)[0]] = True
        else:
            inm = np.zeros((Mk, 0), bool)
        cols = np.unique(ps.tid) if P else np.zeros(0, np.int64)
        onehot = (ps.tid[:, None] == cols[None, :]).astype(np.float32) if P else np.zeros((0, 0), np.float32)
        votes = np.rint(inm.astype(np.float32) @ onehot).astype(int) if Mk and P else np.zeros((Mk, len(cols)), int)
        A = associate(votes, cols, np.array([kinfo[j]['z'] for j in kept]), np.array([kinfo[j]['extent'][2] for j in kept]))
        fr['ms_assoc'] = 1000 * (time.time() - t_a)

        # 4. apply: births, split births (relabel), per-track mask lists
        ev = {}                       # tid -> event name this frame
        tmasks = {}                   # tid -> kept-mask rows (positions in `kept`)
        newly_confirmed = set()
        for t, p in A.primary.items():
            tmasks[t] = [p] + A.unions[t]
            ev[t] = 'union' if A.unions[t] else 'claim'
            if table.claim(t, stamp, self.n_init):         # F1: count the claim, confirm at n_init
                newly_confirmed.add(t)
        # F2: an unclaimed segment inside a confirmed track's inflated 3-D box and depth band is a fragment of that object: united, not born
        absorbed, absorbs = {}, []
        births = list(A.births)
        if self.absorb and births:
            cands = []
            for t in A.primary:                           # only a confirmed track that has its own mask in this frame (its current 3-D box = that mask's); a coasting track is never given a fragment as its mask
                if not table.tracks[t].confirmed:
                    continue
                ks = tmasks[t]
                pk = kinfo[kept[ks[0]]]
                c, e = (pk['centre'], pk['extent']) if len(ks) == 1 else mask_geometry(np.concatenate([kinfo[kept[k]]['pts'] for k in ks]))
                cands.append((t, c, e, pk['z'], pk['extent'][2]))
            if cands:
                kept_births = []
                for k in births:
                    ki = kinfo[kept[k]]
                    t = absorb_target(ki['centre'], ki['z'], cands)
                    if t is None:
                        kept_births.append(k)
                        continue
                    tmasks.setdefault(t, []).append(k)
                    absorbed.setdefault(t, []).append(k)
                    absorbs.append(dict(stamp=stamp, tid=t, x=float(ki['centre'][0]), y=float(ki['centre'][1]), z=float(ki['centre'][2]), mask_px=ki['px']))
                births = kept_births
        for t in absorbed:
            ev[t] = 'absorbed'
        for k in births:
            t = table.birth(stamp, confirmed=self.n_init <= 1)
            tmasks[t] = [k]
            ev[t] = 'birth'
        for k, parent in A.split_births:
            t = table.birth(stamp, confirmed=self.n_init <= 1)
            tmasks[t] = [k]
            ev[t] = 'split_birth'
            if P:
                ps.tid[(ps.tid == parent) & inm[k]] = t
        for t in A.nomask:
            ev[t] = 'merge'
        for t in newly_confirmed:
            ev[t] = 'confirmed'
        for t, tr in table.tracks.items():
            if not tr.confirmed and t in tmasks and ev.get(t) in ('claim', 'union'):
                ev[t] = 'tentative'
        n_merge_masks = len(A.merges)
        own = self._inside_own(inm, tmasks) if P else np.zeros(0, bool)
        if P and len(own):
            ps.last_own[own] = stamp
        # tracks the table knows but nobody claimed
        for t in table.tracks:
            ev.setdefault(t, 'nomask')

        # 5-6. detections and velocity (1)
        readings = {}
        t_v = time.time()
        for t in list(table.tracks):
            tr = table.tracks[t]
            if not tr.confirmed:                      # F1: tentative = tracked internally; no detection, no coasting on points, no velocity reading
                continue
            n_dets_before = len(dets)
            sel = ps.tid == t if P else np.zeros(0, bool)
            n_pts = int(sel.sum())
            med_c = np.median(ps.pc[sel], axis=0) if n_pts else None
            med2 = np.median(ps.pts[sel], axis=0).astype(float) if n_pts else None
            vsel = sel
            if t in tmasks:
                ks = tmasks[t]
                pts = np.concatenate([kinfo[kept[k]]['pts'] for k in ks])
                c, e = mask_geometry(pts) if len(ks) > 1 else (kinfo[kept[ks[0]]]['centre'], kinfo[kept[ks[0]]]['extent'])
                bxs = [kinfo[kept[k]]['box'] for k in ks]
                x0, y0, x1, y1 = min(b[0] for b in bxs), min(b[1] for b in bxs), max(b[2] for b in bxs), max(b[3] for b in bxs)
                table.set_mask_reading(t, c, e, med_c, (x0, y0, x1, y1), med2)
                n_in = int((sel & own).sum()) if P else 0
                vsel = sel & own
                dets.append(Det(t, True, [kept[k] for k in ks], c, e, (x0, y0, x1 - x0, y1 - y0), (0.0, 0.0), n_pts, n_in,
                                sum(kinfo[kept[k]]['px'] for k in ks), 'mask', ev[t]))
            else:
                r = table.detect_without_mask(t, n_pts, med_c, self.n_pub_min)
                if r is not None:
                    c, e = r
                    if tr.box is not None and tr.med2d is not None:
                        sh = (float(med2[0] - tr.med2d[0]), float(med2[1] - tr.med2d[1]))
                        bx0, by0, bx1, by1 = tr.box
                    else:
                        sh, (bx0, by0, bx1, by1) = (0.0, 0.0), (0, 0, 1, 1)
                    dets.append(Det(t, False, [], c, e, (bx0, by0, bx1 - bx0, by1 - by0), sh, n_pts, 0, 0, 'points', ev[t]))
            if len(dets) > n_dets_before:
                table.mark_detection(t, stamp)
            if P and vsel.any():
                n, v, S = velocity_vec(ps.stamps[vsel], ps.pos[vsel], stamp, self.W, None, SPAN_FRAC, self.sigma_floor)
                if n >= self.n_pub_min:
                    readings[t] = (v, S, n)
        fr['ms_vel'] = 1000 * (time.time() - t_v)

        # 7. seeding (per track, on the bounding-box crop of its eroded mask: the same corners masktrack's per-mask call gives, at the cost of the crop)
        t_sd = time.time()
        n_seed = 0
        seed_state = {t: (int(((ps.tid == t) & own).sum()), ps.pts[(ps.tid == t) & own].copy()) for t in tmasks} if P else {t: (0, np.zeros((0, 2), np.float32)) for t in tmasks}
        need = [t for t in tmasks if seed_state[t][0] < N_MIN]
        regions = {}
        if need:                                         # all tracks' seeding regions in one call (the GPU masks do it in one batch), then the per-track corners
            ovl = segment_overlap([kinfo[j]['sel'] for j in kept]) if self.exclusive else np.zeros((len(kept), len(kept)), bool)
            regions = dict(zip(need, masks.seed_regions([tmasks[t] for t in need], kept, ovl, pr.seed_valid, self.erode_it)))
        for t in need:
            n_in, own_pts = seed_state[t]
            cnp = self._seed_corners(regions[t], n_in, own_pts, gray)
            if cnp is None:
                continue
            X = IS.lift_points(d, cnp, self.cx, self.cy, self.fx, self.fy, ZMIN, self.zmax)
            good = np.isfinite(X[:, 2])
            if not good.any() or T_fc is None:
                continue
            X = X[good]
            ps.add(cnp[good], np.full(len(X), t), X, X @ T_fc[0].T + T_fc[1], stamp)
            n_seed += len(X)
        fr['ms_seed'] = 1000 * (time.time() - t_sd)

        # 8. death: no detection for max_age; its points go with it
        dead = table.reap(stamp, self.max_age)
        if dead and len(ps):
            ps.keep(~np.isin(ps.tid, dead))
        if len(ps) and len(table.tracks):
            ps.keep(np.isin(ps.tid, list(table.tracks)))
        elif len(ps):
            ps.keep(np.zeros(len(ps), bool))

        # rows for segfirst_tracks.csv
        dd = {x.tid: x for x in dets}
        mk_of = {}
        for t, ks in tmasks.items():
            mk_of[t] = ks[0]
        for t in list(ev):
            if t in dead:
                evn = 'dead'
            else:
                evn = ev[t]
            x = dd.get(t)
            r = dict(stamp=stamp, tid=t, event=evn, has_mask=int(bool(x and x.has_mask)), mask_px=x.mask_px if x else 0, n_pts=x.n_pts if x else 0,
                     n_in_mask=x.n_in if x else 0, v_top=int(A.v_top[mk_of[t]]) if t in mk_of else -1, v_second=int(A.v_second[mk_of[t]]) if t in mk_of else -1,
                     centre_src=x.centre_src if x else 'none')
            if x:
                r.update(x=x.centre[0], y=x.centre[1], z=x.centre[2], w=x.extent[0], h=x.extent[1], t=x.extent[2])
            rd = readings.get(t)
            if rd:
                v, S, n = rd
                r.update(n_used=n, T=float(v @ np.linalg.solve(S, v)))
            rows.append(r)
        for t in dead:
            if t not in ev:
                rows.append(dict(stamp=stamp, tid=t, event='dead', has_mask=0))
        fr.update(n_tracks=len(table.tracks), n_det=len(dets), n_pts=len(ps), n_births=len(births), n_split_births=len(A.split_births), n_absorbed=len(absorbs), n_confirmed=len(newly_confirmed),
                  n_tentative=sum(1 for tr in table.tracks.values() if not tr.confirmed),
                  n_merge_masks=n_merge_masks, n_seeded=n_seed, n_dead=len(dead), ms_total=1000 * (time.time() - t0))
        diag_job = None
        if self.diag:                 # only cheap Python-state snapshots here; the numpy work runs in DiagJob.compute() (the node calls it from a writer thread)
            diag_job = self._diag_snapshot(stamp, kept, tmasks, A, births, absorbed, dets, dg_reason, dg_nested, mg, valid, xyz, dg, plane, T_fc, conf, allin if P else None,
                                           inimg if P else None, masks.n, ug, vg, Wd, H)
        viz = None
        if self.want_viz:
            seg_tid = {k: t for t, ks in tmasks.items() for k in ks}
            viz = dict(segs=[(kept[k], vz_sel[k], seg_tid.get(k, -1)) for k in range(len(kept))],   # (raw mask index, bool grid, tid or -1 = merge-ignored)
                       pts=ps.pts.copy(), ptid=ps.tid.copy(), fail=vz_fail, confirmed={t: tr.confirmed for t, tr in table.tracks.items()}, grid=(GRID, GRID_OFF))
        return FrameOut(stamp, dets, readings, rows, fr, dead, [(j, kinfo[j]['pts']) for j in kept], absorbs, diag_job, viz)

    # ---- link-1 diagnostic (core.diag only; reads, never writes, the state above)
    def _diag_snapshot(self, stamp, kept, tmasks, A, births, absorbed, dets, dg_reason, dg_nested, mg, valid, xyz, dg, plane, T_fc, conf, allin, inimg, M, ug, vg, Wd, H):
        seg_tid = {k: t for t, ks in tmasks.items() for k in ks}
        assoc = {}
        for t, p in A.primary.items():
            assoc[p] = 'claim'
            for u in A.unions[t]:
                assoc[u] = 'union'
        for ks in absorbed.values():
            for k in ks:
                assoc[k] = 'absorbed'
        for k in births:
            assoc[k] = 'birth'
        for k, _ in A.split_births:
            assoc[k] = 'split_birth'
        for k in A.merges:
            assoc[k] = 'merge'
        for k in A.ignored:
            assoc[k] = 'ignored'
        pub = {x.tid for x in dets if x.has_mask}
        seg = {}
        for k, j in enumerate(kept):
            t = seg_tid.get(k, -1)
            tr = self.table.tracks.get(t)
            seg[j] = dict(seg=k, tid=t, assoc=assoc.get(k, 'none'), state='' if tr is None else ('confirmed' if tr.confirmed else 'tentative'), published=int(t in pub),
                          v_top=int(A.v_top[k]), v_second=int(A.v_second[k]))
        return DiagJob(dict(stamp=stamp, M=M, mg=mg, valid=valid, xyz=xyz, dg=dg, plane=plane, T_fc=T_fc, conf=conf, reason=dg_reason, nested=dg_nested, seg=seg,
                            allin=allin, inimg=inimg, zmax=self.zmax, ug=ug, vg=vg, Wd=Wd, H=H))

    def _seed_corners(self, region, n_in, own_pts, gray):
        """Corner pixels (n, 2) to seed a track with: good-features-to-track on the bounding-box crop (`region` = (x0, y0, crop) from masks.seed_regions: the crop of the
        eroded, seed-valid union of the track's exclusive segment masks, 8 px padded; None when empty), away from the track's existing points own_pts (n_in of them).
        None when there is no mask pixel or no corner."""
        if region is None:
            return None
        x0, y0, er = region
        for p in own_pts:
            cv2.circle(er, (int(round(p[0])) - x0, int(round(p[1])) - y0), self.min_dist, 0, -1)    # er is the crop: the circle in crop coordinates
        cn = cv2.goodFeaturesToTrack(gray[y0:y0 + er.shape[0], x0:x0 + er.shape[1]], maxCorners=N_TARGET - n_in, qualityLevel=self.seed_quality,
                                     minDistance=self.min_dist, mask=er, blockSize=5)
        if cn is None:
            return None
        return cn.reshape(-1, 2) + np.array([x0, y0], np.float32)

    def _seed_valid(self, d, plane):
        """uint8 image: valid depth in range and not ground, full resolution (seeding region)."""
        with np.errstate(invalid='ignore'):
            v = np.isfinite(d) & (d > ZMIN) & (d < self.zmax)
        if plane is not None:
            H, W = d.shape
            u = ((np.arange(W) - self.cx) / self.fx)[None, :]
            vv = ((np.arange(H) - self.cy) / self.fy)[:, None]
            with np.errstate(invalid='ignore'):
                h = (plane.up[0] * u + plane.up[1] * vv + plane.up[2]) * d + plane.t_z
                v &= h >= self.ground_z_max
        return v.astype(np.uint8)


class DiagJob:
    """The numpy work of the link-1 dump of one frame (core.diag): per raw mask the pixel counts after each background filter (stride-4 grid, x16 = pixels), the first
    filter that drops it, bbox, median depth, robust 3-D centre (fixed frame) and gravity extent (range-cut, ground-removed points; all depth-valid points when too few
    remain; an even 300-point subsample, 5-95 % ranges), the exclusive-segment fate (segment index, track id, association event, track state, published, votes) and the
    number of tracked points inside the raw mask; plus the two label maps. Holds references to the frame's arrays (never modified after process()), so it can run in
    another thread; compute() does not touch the core."""

    def __init__(self, c):
        self.c = c

    def compute(self):
        c = self.c
        M, mg, dg, xyz = c['M'], c['mg'], c['dg'], c['xyz']
        dvalid = np.isfinite(dg) & (dg > ZMIN)
        rvalid = dvalid & (dg < c['zmax'])
        B = gravity_basis(None if c['plane'] is None else c['plane'].up)
        f = GRID * GRID
        if M:
            n_all = mg.reshape(M, -1).sum(axis=1) * f
            n_depth = (mg & dvalid).reshape(M, -1).sum(axis=1) * f
            n_range = (mg & rvalid).reshape(M, -1).sum(axis=1) * f
            iu_all, iv_all = mg.any(axis=1), mg.any(axis=2)
        T_fc, conf = c['T_fc'], c['conf']
        rows = []
        for j in range(M):
            sel_all = mg[j]
            sel = sel_all & c['valid']
            n_rg = int(sel.sum()) * f
            reason = c['reason'][j]
            if reason == 'ok':
                drop = 'nested' if j in c['nested'] else 'none'
            elif reason == 'size':
                drop = 'size'
            elif n_all[j] < MIN_MASK_VALID_PX:
                drop = 'below500'
            elif n_depth[j] < MIN_MASK_VALID_PX:
                drop = 'nodepth'
            elif n_range[j] < MIN_MASK_VALID_PX:
                drop = 'range'
            else:
                drop = 'ground'
            r = dict(stamp=c['stamp'], mask=j, conf=(float(conf[j]) if conf is not None and j < len(conf) else None), area_px=int(n_all[j]), n_depth_px=int(n_depth[j]),
                     n_range_px=int(n_range[j]), n_rg_px=n_rg, drop=drop, seg=-1, tid=-1, assoc='', state='', published=0, n_pts_in=0, v_top=-1, v_second=-1)
            r.update(c['seg'].get(j, {}))
            if n_all[j]:
                iu, iv = np.nonzero(iu_all[j])[0], np.nonzero(iv_all[j])[0]
                r.update(x0=int(max(GRID_OFF + GRID * iu[0] - GRID // 2, 0)), y0=int(max(GRID_OFF + GRID * iv[0] - GRID // 2, 0)),
                         x1=int(min(GRID_OFF + GRID * iu[-1] + GRID // 2, c['Wd'])), y1=int(min(GRID_OFF + GRID * iv[-1] + GRID // 2, c['H'])))
            if n_depth[j]:
                dd = dg[sel_all & dvalid]
                r['med_depth'] = float(np.median(dd[::-(-len(dd) // DIAG_MAX_PTS)] if len(dd) > DIAG_MAX_PTS else dd))
            pts = xyz[sel] if n_rg >= 3 * f else xyz[sel_all & dvalid]
            if len(pts) >= 3:
                if len(pts) > DIAG_MAX_PTS:
                    pts = pts[::-(-len(pts) // DIAG_MAX_PTS)]
                n = len(pts)
                i0, i1 = int(0.05 * (n - 1)), int(np.ceil(0.95 * (n - 1)))
                sp = np.sort(pts, axis=0)
                ctr = 0.5 * (sp[i0] + sp[i1])
                if T_fc is not None:
                    ctr = T_fc[0] @ ctr + T_fc[1]
                r.update(cx=float(ctr[0]), cy=float(ctr[1]), cz=float(ctr[2]))
                sg = np.sort(pts @ B, axis=0)
                g = sg[i1] - sg[i0]
                r.update(ext_h1=float(g[0]), ext_h2=float(g[1]), ext_v=float(g[2]))
            rows.append(r)
        if M and c['allin'] is not None:
            n_in = (c['allin'] & c['inimg'][None, :]).sum(axis=1)
            for j, r in enumerate(rows):
                r['n_pts_in'] = int(n_in[j])
        small = np.zeros(mg.shape[1:], np.uint8)
        large = np.zeros(mg.shape[1:], np.uint8)
        if M:
            order = np.argsort(-n_all, kind='stable')      # largest area first
            for j in order:                                  # the smallest covering mask is written last
                small[mg[j]] = min(j + 1, 255)
            for j in order[::-1]:                            # the largest covering mask is written last
                large[mg[j]] = min(j + 1, 255)
        return rows, (small, large)


# ------------------------------------------------------------------------------------------------- logs (shared by the node and the offline driver)
TRACK_COLS = ('stamp', 'tid', 'event', 'has_mask', 'mask_px', 'n_pts', 'n_in_mask', 'v_top', 'v_second', 'centre_src', 'x', 'y', 'z', 'w', 'h', 't', 'n_used', 'T')
FRAME_COLS = ('stamp', 'n_masks_raw', 'n_after_range_ground', 'n_after_size', 'n_tracks', 'n_det', 'n_pts', 'ms_sam', 'ms_stats', 'ms_klt', 'ms_assoc', 'ms_seed',
              'ms_vel', 'ms_pub', 'ms_total', 'n_births', 'n_split_births', 'n_merge_masks', 'n_seeded', 'n_dead', 'ms_part', 'n_segments', 'n_nested_dropped', 'n_absorbed', 'n_confirmed', 'n_tentative',
              # stall timers (2026-11-25, logging only; appended, set by segfirst_node, empty in the offline driver): see the segfirst_node docstring
              'ms_qwait', 'ms_img', 'ms_tf_fixed', 'ms_tf_ground', 'ms_claim', 'ms_inline', 'ms_mk', 'ms_core', 'ms_pubbox', 'ms_pubsend', 'ms_lock', 'ms_diagq', 'ms_gap',
              'ms_logw_prev', 'obs_n', 'obs_ms_sum', 'obs_ms_max', 'obs_tf_ms_max',
              # phase 2 (overlap): ms_pre = SegFirstCore.pre (KLT + grid + valid + seed_valid, run while FastSAM computes; ms_klt is part of it, ms_stats is no longer),
              # claim_hit = 1 when the stage-1 result was claimed (0 = FastSAM ran inline; ms_claim is then the wait after pre, ms_inline the own FastSAM)
              'ms_pre', 'claim_hit')
ABSORB_COLS = ('stamp', 'tid', 'x', 'y', 'z', 'mask_px')


DIAG_COLS = ('stamp', 'mask', 'conf', 'area_px', 'x0', 'y0', 'x1', 'y1', 'med_depth', 'cx', 'cy', 'cz', 'ext_h1', 'ext_h2', 'ext_v', 'n_depth_px', 'n_range_px', 'n_rg_px',
             'drop', 'seg', 'tid', 'assoc', 'state', 'published', 'n_pts_in', 'v_top', 'v_second')


class DiagLogs:
    """segfirst_diag.csv.gz (one row per raw FastSAM mask per frame, DIAG_COLS; `state` is tentative / confirmed, the node overwrites it with latched) and
    segfirst_diag_labels.bin.gz: header int32 (h, w) of the stride-4 grid, then per frame float64 stamp + uint8 (h, w) smallest-covering + uint8 (h, w) largest-covering
    raw mask index + 1 (0 = no mask)."""

    def __init__(self, log_dir, prefix='segfirst_diag'):
        import gzip
        import os
        self.csv = gzip.open(os.path.join(log_dir, prefix + '.csv.gz'), 'wt', compresslevel=4)
        self.lab = gzip.open(os.path.join(log_dir, prefix + '_labels.bin.gz'), 'wb', compresslevel=4)
        self.csv.write(','.join(DIAG_COLS) + '\n')
        self._hdr = False

    def write(self, stamp, rows, labels):
        for r in rows:
            self.csv.write(','.join(SegLogs._f(k, r.get(k)) for k in DIAG_COLS) + '\n')
        if labels is not None:
            if not self._hdr:
                self.lab.write(np.array(labels[0].shape, np.int32).tobytes())
                self._hdr = True
            self.lab.write(np.float64(stamp).tobytes() + labels[0].tobytes() + labels[1].tobytes())

    def flush(self):
        self.csv.flush()
        self.lab.flush()

    def close(self):
        self.csv.close()
        self.lab.close()


class SegLogs:
    """segfirst_tracks.csv.gz (one row per track per frame: event = claim / union / split_birth / birth / merge / nomask / dead) and segfirst_frame.csv.gz."""

    def __init__(self, log_dir, prefix='segfirst'):
        import gzip
        import os
        self.tr = gzip.open(os.path.join(log_dir, prefix + '_tracks.csv.gz'), 'wt', compresslevel=4)
        self.fr = gzip.open(os.path.join(log_dir, prefix + '_frame.csv.gz'), 'wt', compresslevel=4)
        self.ab = gzip.open(os.path.join(log_dir, prefix + '_absorb.csv.gz'), 'wt', compresslevel=4)
        self.ab.write(','.join(ABSORB_COLS) + '\n')
        self.tr.write(','.join(TRACK_COLS) + '\n')
        self.fr.write(','.join(FRAME_COLS) + '\n')

    @staticmethod
    def _f(k, v):
        if v is None:
            return ''
        if k == 'stamp':
            return '%.6f' % v
        if isinstance(v, (float, np.floating)):
            return '%.5g' % v
        return str(v)

    def write(self, out, ms_sam=float('nan'), ms_pub=float('nan'), ms_total=None, extra=None):
        for r in out.rows:
            self.tr.write(','.join(self._f(k, r.get(k)) for k in TRACK_COLS) + '\n')
        for a in (out.absorbs or ()):
            self.ab.write(','.join(self._f(k, a.get(k)) for k in ABSORB_COLS) + '\n')
        f = dict(out.frame)
        f['ms_sam'], f['ms_pub'] = ms_sam, ms_pub
        if ms_total is not None:
            f['ms_total'] = ms_total
        if extra:
            f.update(extra)
        self.fr.write(','.join(self._f(k, f.get(k)) for k in FRAME_COLS) + '\n')

    def flush(self):
        self.tr.flush()
        self.fr.flush()
        self.ab.flush()

    def close(self):
        self.tr.close()
        self.fr.close()
        self.ab.close()
