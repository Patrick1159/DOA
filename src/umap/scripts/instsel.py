"""
Track-guided instance selection (switch 2, legacy/instsel): the numpy part, without ROS or torch, so it can be unit-tested
(test/instsel_test.py). Design: .planning/2026-11-24-kf-controlled/masktrack_switch2_design.md.

Per detection j with measured centre z_j (fine-stage output frame):
  candidate tracks   = fed-back tracks whose predicted gate contains z_j:  d2(z_j; x_hat_k, S_k) <= GATE_CHI2,
                       x_hat = A(dt) x, P_hat = A P A', S = P_hat_pos + R(depth(z_j)), no Q, dt = t - state_time (0 <= dt <= MAX_AGE).
  eligible instances = instances whose 3-D median m_i lies in the gate of at least one candidate track.
  score(i)           = max over such tracks k of max over the gallery of k of cos(f_i, g)   (gallery = last K distinct descriptors).
The eligible instance with the highest score is chosen; if there is none the caller falls back to the box max-IoU instance of switch 1.
"""
import collections

import numpy as np

GATE_CHI2 = 11.34          # chi2_{3, 0.99}, the fine stage's gate value (rematch/GATE_CHI2)
MAX_AGE = 0.5              # s: feedback older than this = track absent
GALLERY_K = 5              # last K distinct descriptors per track id (pre-declared)
MIN_DESC_DIM = 16          # shorter vectors are the aggregator's placeholder ([1,1,1]) and are not descriptors


def meas_R(depth, legacy_R, a_d, b_d, a_l, b_l):
    """Position measurement covariance the fine filter uses at optical-axis depth `depth` (output frame = optical frame)."""
    if legacy_R:
        return 0.1 * np.eye(3)
    sd = a_d + b_d * depth * depth
    sl = a_l + b_l * depth
    return np.diag([sl * sl, sl * sl, sd * sd])


def predict(x, P, dt):
    """Constant-velocity prediction of a [pos, vel] state over dt, no process noise. Returns (x_hat (6,), P_hat (6,6))."""
    A = np.eye(6)
    A[0:3, 3:6] = dt * np.eye(3)
    return A @ x, A @ P @ A.T


def gate_d2(z, x_hat, P_hat, R):
    """Squared Mahalanobis distance of position z to the predicted position, S = P_hat_pos + R."""
    S = P_hat[:3, :3] + R
    nu = np.asarray(z, float) - x_hat[:3]
    try:
        return float(nu @ np.linalg.solve(S, nu))
    except np.linalg.LinAlgError:
        return float('inf')


class Gallery:
    """Per track id ring buffer of the last K distinct descriptors. A descriptor equal to the newest stored one is not added
    (the fine stage keeps the old descriptor in frames without an update). Dropped when the id leaves the feedback."""

    def __init__(self, k=GALLERY_K):
        self.k = k
        self.g = {}

    def update(self, tracks):
        """tracks: iterable of (id, descriptor array or None)."""
        ids = set()
        for tid, desc in tracks:
            ids.add(tid)
            buf = self.g.setdefault(tid, collections.deque(maxlen=self.k))
            if desc is None or len(desc) < MIN_DESC_DIM:
                continue
            d = np.asarray(desc, np.float32)
            n = float(np.linalg.norm(d))
            if not np.isfinite(n) or n <= 0:
                continue
            d = d / n
            if buf and np.array_equal(buf[-1], d):
                continue
            buf.append(d)
        for tid in [t for t in self.g if t not in ids]:
            del self.g[tid]

    def get(self, tid):
        return list(self.g.get(tid, ()))

    def copy(self):
        c = Gallery(self.k)
        c.g = {t: collections.deque(b, maxlen=self.k) for t, b in self.g.items()}
        return c


def predict_tracks(tracks, stamp, max_age=MAX_AGE):
    """tracks: {id: (state_time, x(6), P(6,6))} -> {id: (x_hat, P_hat, dt)} for the tracks with 0 <= stamp - state_time <= max_age."""
    out = {}
    for tid, (st, x, P) in tracks.items():
        dt = stamp - st
        if dt < -1e-6 or dt > max_age:
            continue
        dt = max(dt, 0.0)
        xh, Ph = predict(x, P, dt)
        out[tid] = (xh, Ph, dt)
    return out


def candidate_tracks(z, depth, preds, rfn, gate=GATE_CHI2):
    """ids of the predicted tracks whose gate contains the detection centre z (optical-axis depth `depth`)."""
    R = rfn(depth)
    return [tid for tid, (xh, Ph, _) in preds.items() if gate_d2(z, xh, Ph, R) <= gate]


def instance_tracks(m, cand_ids, preds, rfn, gate=GATE_CHI2):
    """ids among cand_ids whose gate contains the instance's 3-D median m (R at the depth of m)."""
    R = rfn(float(m[2]))
    return [tid for tid in cand_ids if gate_d2(m, preds[tid][0], preds[tid][1], R) <= gate]


def score_instance(f, tids, gallery):
    """(score, best track id): max cosine between descriptor f (L2-normalised here) and the gallery descriptors of tids.
    (nan, None) if none of the tracks has a gallery."""
    f = np.asarray(f, np.float32)
    n = float(np.linalg.norm(f))
    if n <= 0 or not np.isfinite(n):
        return float('nan'), None
    f = f / n
    best, btid = -np.inf, None
    for tid in tids:
        for g in gallery.get(tid):
            c = float(f @ g)
            if c > best:
                best, btid = c, tid
    if btid is None:
        return float('nan'), None
    return best, btid


def choose(scores):
    """Index of the highest finite score (first on ties), or None. scores: list of (score, track id) or None for an ineligible instance."""
    bi, bs = None, -np.inf
    for i, s in enumerate(scores):
        if s is None or s[1] is None or not np.isfinite(s[0]):
            continue
        if s[0] > bs:
            bi, bs = i, s[0]
    return bi


def select_frame(frame_stamps, max_obs_stamp, tol):
    """Load shedding of masktrack_node (~shed): index into the queue of frame stamps (oldest first) of the frame to process next.
    A frame of stamp s is READY when max_obs_stamp >= s - tol (the coarse message of that stamp has arrived). Returns the index of the newest
    ready frame (the frames before it are shed), or 0 (the head, as without shedding) when no frame is ready."""
    best = 0
    for i, s in enumerate(frame_stamps):
        if max_obs_stamp >= s - tol:
            best = i
    return best


# ---------------------------------------------------------------------------------------------------------------------------------
# masktrack_node perf package (2026-11-25): vectorised depth lifting and the FastSAM stage-1 cache. Pure numpy / python so they are unit-tested
# without ROS or torch (test_masktrack_perf.py); the node calls them.
# ---------------------------------------------------------------------------------------------------------------------------------
LIFT_ZMIN, LIFT_ZMAX = 0.2, 6.0      # same constants as masktrack_node.ZMIN / ZMAX (the node passes its own)

# A numpy float32 scalar combined with a Python float: numpy >= 2 (NEP 50) keeps float32, numpy 1.x gives float64. The loop version of the lifting
# (`lift_at`, a scalar chain) therefore computes in float32 or float64 depending on the installed numpy; `lift_points` reproduces whichever it is.
_SCALAR_OPS_PROMOTE = (np.float32(1.0) - 1.0).dtype == np.float64


def lift_at(d, u, v, cx, cy, fx, fy, zmin=LIFT_ZMIN, zmax=LIFT_ZMAX):
    """Reference (loop) version, the former MaskTrackNode._lift_at verbatim: depth at subpixel (u, v) = median of the valid 3x3 around the rounded pixel;
    camera-frame X, Y, Z or NaNs."""
    H, W = d.shape
    ui, vi = int(round(u)), int(round(v))
    if ui < 1 or vi < 1 or ui >= W - 1 or vi >= H - 1:
        return (np.nan,) * 3
    w = d[vi - 1:vi + 2, ui - 1:ui + 2].ravel()
    w = w[(w > zmin) & (w < zmax)]
    if len(w) < 3:
        return (np.nan,) * 3
    z = float(np.median(w))
    return ((u - cx) * z / fx, (v - cy) * z / fy, z)


def lift_points(d, uv, cx, cy, fx, fy, zmin=LIFT_ZMIN, zmax=LIFT_ZMAX):
    """Vectorised `lift_at` over the rows of uv (n, 2): returns (n, 3) float64, NaN rows where `lift_at` returns NaNs. Bit-identical to the loop
    `np.array([lift_at(d, u, v, ...) for u, v in uv])` (tested on random inputs):
      - round: np.rint = Python round on a numpy float (half to even);
      - median of the valid 3x3 values: invalid values sorted to the end, the two middle valid values lo, hi picked by count n, median = (lo + hi) * 0.5 in the
        dtype of d. np.median does mean([lo, hi]) = (lo + hi) / 2 in that dtype; for odd n lo == hi so the result is the middle value exactly;
      - X, Y: same operand order ((u - cx) * z / fx) in the dtype the scalar chain uses (see _SCALAR_OPS_PROMOTE); Z is the median itself."""
    uv = np.asarray(uv)
    n = len(uv)
    out = np.full((n, 3), np.nan)
    if n == 0:
        return out
    H, W = d.shape
    u, v = uv[:, 0], uv[:, 1]
    ui = np.rint(u).astype(np.int64)
    vi = np.rint(v).astype(np.int64)
    inb = (ui >= 1) & (vi >= 1) & (ui < W - 1) & (vi < H - 1)
    idx = np.nonzero(inb)[0]
    if not len(idx):
        return out
    off = np.arange(-1, 2)
    win = d[(vi[idx, None, None] + off[None, :, None]), (ui[idx, None, None] + off[None, None, :])].reshape(len(idx), 9)
    valid = (win > zmin) & (win < zmax)
    cnt = valid.sum(axis=1)
    good = cnt >= 3
    idx, win, valid, cnt = idx[good], win[good], valid[good], cnt[good]
    if not len(idx):
        return out
    srt = np.sort(np.where(valid, win, np.inf).astype(win.dtype), axis=1)
    lo = np.take_along_axis(srt, ((cnt - 1) // 2)[:, None], axis=1)[:, 0]
    hi = np.take_along_axis(srt, (cnt // 2)[:, None], axis=1)[:, 0]
    z = (lo + hi) * 0.5
    uu, vv = u[idx], v[idx]
    if _SCALAR_OPS_PROMOTE:                    # numpy 1.x: the scalar chain is float64 throughout
        uu, vv, zc = uu.astype(np.float64), vv.astype(np.float64), z.astype(np.float64)
    else:                                      # numpy >= 2: float32 point coordinates keep the chain in float32 (python floats are weak)
        zc = z.astype(uu.dtype) if uu.dtype.kind == 'f' else z
    out[idx, 0] = (uu - cx) * zc / fx
    out[idx, 1] = (vv - cy) * zc / fy
    out[idx, 2] = z.astype(np.float64)
    return out


def pick_frame(stamps, inflight, done):
    """Which frame the segfirst worker takes when it becomes free (the consumer follows the producer). `stamps` = the queued frames' stamps in arrival order (oldest first, non-empty),
    `inflight` = the stamp stage 1 is computing (or None), `done` = the newest stamp the worker has reached. Returns (index of the chosen frame, indices of the shed frames).
    If stage 1 is computing a frame that is still queued and newer than `done`, take that one: its FastSAM result arrives as a cache hit and no GPU work is wasted. Otherwise take the newest
    frame (stage 1 is idle and takes it at once). Frames older than the chosen one are shed; newer frames stay queued for the next iteration."""
    k = len(stamps) - 1
    if inflight is not None and inflight > done:
        for i, s in enumerate(stamps):
            if s == inflight:
                k = i
                break
    return k, list(range(k))


class SamPipeline:
    """Bookkeeping of the FastSAM pipelining (~sam_pipeline) of masktrack_node: no threads and no locks in here, the node calls it with its condition
    lock held.

    Stage 1 (a thread) runs FastSAM on the NEWEST arrived frame whenever it is idle:  offer() on every arriving frame (a pending frame that was not
    started is replaced: at most one pending frame, so shedding is respected), take() when idle, finish() with the result.
    Stage 2 (the worker) asks claim(stamp) before it would run FastSAM itself:
        'hit'  - the result is cached (returned, and removed from the cache);
        'wait' - stage 1 is running exactly this frame: the caller waits and asks again (no duplicate GPU work);
        'miss' - the caller runs FastSAM itself, as without the pipeline (a pending, not yet started offer of the same stamp is withdrawn).
    follow=True (segfirst): the worker may mark a frame done while stage 1 has not taken it yet (both threads wake on the same offer); stage 1 then still runs it and claim() waits for it
    instead of withdrawing it (the frame would otherwise be computed inline after pre, in series, with no overlap). Default False = masktrack_node's behaviour.
    mark_done(stamp): the worker has reached `stamp`; frames at or before it are of no use to stage 1 any more, cached results older than it are dropped.
    The cache holds the last `cap` results (insertion order)."""

    def __init__(self, cap=4, follow=False):
        self.cap = int(cap)
        self.follow = bool(follow)    # segfirst worker (consumer follows the producer): a pending frame of the worker's own stamp is stage 1's to run (see take / claim)
        self.cache = collections.OrderedDict()
        self.pending = None            # (stamp, item) offered, not yet taken
        self.inflight = None           # stamp stage 1 is computing
        self.done = -np.inf
        self.n_offered = self.n_replaced = self.n_skipped = self.n_run = self.n_hit = self.n_miss = self.n_evicted = 0

    def offer(self, stamp, item):
        self.n_offered += 1
        if self.pending is not None:
            self.n_replaced += 1
        self.pending = (stamp, item)

    def take(self):
        p, self.pending = self.pending, None
        if p is None:
            return None
        if p[0] < self.done or (p[0] == self.done and not self.follow):    # follow: the worker has reached this very frame and waits for stage 1 to run it (claim 'wait')
            self.n_skipped += 1
            return None
        self.inflight = p[0]
        return p

    def finish(self, stamp, val):
        """val None = stage 1 failed on this frame (nothing cached; the worker will find a miss)."""
        if self.inflight == stamp:
            self.inflight = None
        if val is None:
            return
        self.n_run += 1
        self.cache[stamp] = val
        while len(self.cache) > self.cap:
            self.cache.popitem(last=False)
            self.n_evicted += 1

    def claim(self, stamp):
        if stamp in self.cache:
            self.n_hit += 1
            return 'hit', self.cache.pop(stamp)
        if self.inflight == stamp:
            return 'wait', None
        if self.pending is not None and self.pending[0] == stamp:
            if self.follow:
                return 'wait', None       # stage 1 is awake (the offer notified it) and takes it next: no inline duplicate, no lost overlap
            self.pending = None
        self.n_miss += 1
        return 'miss', None

    def mark_done(self, stamp):
        self.done = max(self.done, stamp)
        for s in [s for s in self.cache if s < self.done]:
            del self.cache[s]
            self.n_evicted += 1
