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
