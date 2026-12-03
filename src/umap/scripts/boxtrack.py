"""
boxtrack: ablation row 1 "no point tracking" of the SCOT front end (2026-12-02, user-approved design).

Keeps the segmentation (FastSAM masks -> segtrack.segments: range / ground / size filters and the exclusive partition, exactly as SCOT) and replaces
what the labelled KLT points do in SCOT (identity by point votes, velocity by the points' fixed-frame history, coasting on points, seeding) with a
SORT-style tracker on the segments' 3-D centres:
  - per track a constant-velocity Kalman filter in the fixed frame, state (x, y, z, vx, vy, vz), white-acceleration process noise of spectral density q
    per axis, position measurement noise r (std, m) per axis;
  - association: Hungarian assignment (scipy linear_sum_assignment) on the squared Mahalanobis distance of each segment centre to each track's
    prediction, gated at chi2_3(0.99) = 11.34 (the coarse latch's threshold);
  - birth from an unassigned segment (velocity prior std sigma_v0); confirmation after n_init assignments (SORT min_hits, DeepSORT n_init = 3,
    as in SCOT); death after max_age without an assignment (the coarse tracker's MAX_TRACKER_AGE, as in SCOT);
  - no detection without a segment (SORT publishes no coasting predictions);
  - velocity reading of a confirmed, assigned track, format (v (3,), Sigma (3, 3), n) as SCOT's point velocity, so the coarse latch, the fine KF and
    everything downstream are unchanged. vel_mode 'kf' (approved design): (KF velocity, KF velocity covariance, number of assignments). vel_mode 'window':
    SCOT's own reading rule (segtrack.velocity_vec, window W, floor sigma_floor) applied to the box centre's fixed-frame history, i.e. one 'point' = the
    box centre (n = 1). 'kf' has a steady-state velocity std of 0.3-0.45 m/s for any reasonable q, r, so the coarse chi2 latch passes only above
    about 1-1.5 m/s; 'window' keeps SCOT's latch semantics (Sigma = floor^2). Which one is the row is the user's decision (2026-12-02).
Defaults q = 0.30, r = 0.316 m are the v1 coarse KF's values (the v1-equivalent setting of the 2026-11-24 KF diagnosis); sigma_v0 = 1.5 m/s is about a
walking speed. None is tuned for this row.

Same interface as segtrack.SegFirstCore as far as segfirst_node uses it: pre(), post() -> FrameOut, process(), table.tracks (objects with .confirmed),
want_viz, erode_it, min_dist. No points: FrameOut.viz is None, diag is not supported.
"""
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

import segtrack as ST

CHI2_3_99 = 11.34
Q_DEFAULT = 0.30
R_DEFAULT = 0.316
SIGMA_V0 = 1.5


class BoxTrack:
    __slots__ = ('tid', 'x', 'P', 't', 'hits', 'confirmed', 'last_det')

    def __init__(self, tid, z, stamp, r, sigma_v0, confirmed):
        self.tid = tid
        self.x = np.r_[np.asarray(z, float), np.zeros(3)]
        self.P = np.diag([r * r] * 3 + [sigma_v0 * sigma_v0] * 3)
        self.t = stamp
        self.hits = 1
        self.confirmed = confirmed
        self.last_det = stamp


class BoxTable:
    def __init__(self):
        self.tracks = {}
        self.next_id = 0


def cv_matrices(dt, q):
    """Constant-velocity transition F and white-acceleration process noise Q (spectral density q per axis) for 3 axes, state (p, v)."""
    F = np.eye(6)
    F[:3, 3:] = dt * np.eye(3)
    Q = np.zeros((6, 6))
    Q[:3, :3] = q * dt ** 3 / 3 * np.eye(3)
    Q[:3, 3:] = Q[3:, :3] = q * dt ** 2 / 2 * np.eye(3)
    Q[3:, 3:] = q * dt * np.eye(3)
    return F, Q


class BoxTrackCore:
    def __init__(self, fx, fy, cx, cy, zmax, max_track_age=0.7, n_init=ST.N_INIT, ground_z_max=ST.GROUND_Z_MAX, exclusive=True,
                 q=Q_DEFAULT, r=R_DEFAULT, sigma_v0=SIGMA_V0, gate=CHI2_3_99, vel_mode='kf', W=ST.W_DEFAULT, sigma_floor=ST.SIGMA_FLOOR):
        if vel_mode not in ('kf', 'window'):
            raise ValueError('vel_mode must be kf or window, got %r' % vel_mode)
        self.vel_mode, self.W, self.sigma_floor = vel_mode, float(W), float(sigma_floor)
        self.hist = {}                            # tid -> (stamps list, fixed-frame centre list), newest last, trimmed to W + 0.15 s (vel_mode window)
        self.fx, self.fy, self.cx, self.cy, self.zmax = fx, fy, cx, cy, zmax
        self.max_age, self.n_init, self.ground_z_max, self.exclusive = max_track_age, int(n_init), ground_z_max, exclusive
        self.q, self.r, self.sigma_v0, self.gate = float(q), float(r), float(sigma_v0), float(gate)
        self.R = self.r * self.r * np.eye(3)
        self.H = np.hstack([np.eye(3), np.zeros((3, 3))])
        self.table = BoxTable()
        self.want_viz = False
        self.diag = False
        self.erode_it = self.min_dist = -1        # point-tracker settings: not used here (only logged by the node)
        self._grid_cache = None

    _grid_xyz = ST.SegFirstCore._grid_xyz

    def pre(self, stamp, gray, d, T_fc, plane):
        """SegFirstCore.pre without step 1 (KLT) and without the seeding map: the stride-4 xyz grid and the range / ground `valid` map."""
        t0 = time.time()
        H, Wd = gray.shape
        fr = dict(stamp=stamp, ms_klt=0.0)
        xyz, ug, vg = self._grid_xyz(d, H, Wd)
        dg = xyz[..., 2]
        with np.errstate(invalid='ignore'):
            valid = np.isfinite(dg) & (dg > ST.ZMIN) & (dg < self.zmax)
        if plane is not None:
            with np.errstate(invalid='ignore'):
                valid &= (xyz @ plane.up + plane.t_z) >= self.ground_z_max
        fr['ms_pre'] = 1000 * (time.time() - t0)
        return ST.Pre(t0, stamp, gray, d, T_fc, plane, H, Wd, fr, None, xyz, ug, vg, dg, valid, None)

    def process(self, stamp, gray, d, masks, T_fc, plane, conf=None):
        return self.post(self.pre(stamp, gray, d, T_fc, plane), masks, conf)

    def predict(self, tr, stamp):
        dt = stamp - tr.t
        if dt > 0:
            F, Q = cv_matrices(dt, self.q)
            tr.x = F @ tr.x
            tr.P = F @ tr.P @ F.T + Q
            tr.t = stamp

    def assign(self, tids, Z):
        """Hungarian assignment of the measurements Z (m, 3) to the (already predicted) tracks tids on the squared Mahalanobis distance, gated.
        Returns (pairs [(tid, j)], d2 (n, m))."""
        n, m = len(tids), len(Z)
        d2 = np.full((n, m), np.inf)
        for i, t in enumerate(tids):
            tr = self.table.tracks[t]
            S = self.H @ tr.P @ self.H.T + self.R
            e = Z - tr.x[:3]
            d2[i] = np.einsum('ij,ij->i', e @ np.linalg.inv(S), e)
        if n == 0 or m == 0:
            return [], d2
        C = np.where(d2 <= self.gate, d2, 1e9)
        ri, ci = linear_sum_assignment(C)
        return [(tids[i], j) for i, j in zip(ri, ci) if d2[i, j] <= self.gate], d2

    def _push(self, t, stamp, z):
        st, ps_ = self.hist.setdefault(t, ([], []))
        st.append(stamp)
        ps_.append(np.asarray(z, float).copy())
        while st and stamp - st[0] > self.W + 0.15:
            st.pop(0)
            ps_.pop(0)

    def update(self, tr, z):
        S = self.H @ tr.P @ self.H.T + self.R
        K = tr.P @ self.H.T @ np.linalg.inv(S)
        tr.x = tr.x + K @ (z - tr.x[:3])
        I_KH = np.eye(6) - K @ self.H
        tr.P = I_KH @ tr.P @ I_KH.T + K @ self.R @ K.T          # Joseph form
        tr.P = 0.5 * (tr.P + tr.P.T)

    def post(self, pr, masks, conf=None):
        t0 = pr.t0
        stamp, T_fc, fr = pr.stamp, pr.T_fc, pr.fr
        mg, kept, kinfo, kept_pre, dg_reason, vz_sel = ST.segments(pr, masks, self.exclusive, False)
        tab = self.table
        t_a = time.time()
        # segment centres in the fixed frame (no transform: no measurement this frame, tracks only age)
        Zc = np.array([kinfo[j]['centre'] for j in kept], float).reshape(-1, 3)
        Z = Zc @ T_fc[0].T + T_fc[1] if (T_fc is not None and len(kept)) else np.zeros((0, 3))
        tids = sorted(tab.tracks)
        for t in tids:
            self.predict(tab.tracks[t], stamp)
        pairs, _ = self.assign(tids, Z) if len(Z) else ([], None)
        ev, seg_of, newly = {}, {}, set()
        for t, j in pairs:
            tr = tab.tracks[t]
            self.update(tr, Z[j])
            tr.hits += 1
            tr.last_det = stamp
            seg_of[t] = j
            self._push(t, stamp, Z[j])
            if not tr.confirmed and tr.hits >= self.n_init:
                tr.confirmed = True
                newly.add(t)
            ev[t] = 'confirmed' if t in newly else ('claim' if tr.confirmed else 'tentative')
        used = {j for _, j in pairs}
        births = [j for j in range(len(Z)) if j not in used]
        for j in births:
            t = tab.next_id
            tab.next_id += 1
            tab.tracks[t] = BoxTrack(t, Z[j], stamp, self.r, self.sigma_v0, confirmed=self.n_init <= 1)
            seg_of[t] = j
            self._push(t, stamp, Z[j])
            ev[t] = 'birth'
        fr['ms_assoc'] = 1000 * (time.time() - t_a)

        dets, readings, rows = [], {}, []
        t_v = time.time()
        for t, j in seg_of.items():
            tr = tab.tracks[t]
            if not tr.confirmed:
                continue
            ki = kinfo[kept[j]]
            x0, y0, x1, y1 = ki['box']
            dets.append(ST.Det(t, True, [kept[j]], ki['centre'], ki['extent'], (x0, y0, x1 - x0, y1 - y0), (0.0, 0.0), 0, 0, ki['px'], 'mask', ev[t]))
            if self.vel_mode == 'kf':
                if tr.hits >= 2:                             # velocity is observable from two assignments on
                    readings[t] = (tr.x[3:].copy(), tr.P[3:, 3:].copy(), int(tr.hits))
            else:
                st, ps_ = self.hist[t]
                n, v, S = ST.velocity_vec(np.array(st)[None], np.array(ps_)[None], stamp, self.W, None, ST.SPAN_FRAC, self.sigma_floor)
                if n:
                    readings[t] = (v, S, int(n))
        fr['ms_vel'] = 1000 * (time.time() - t_v)
        dead = [t for t, tr in tab.tracks.items() if stamp - tr.last_det > self.max_age]
        for t in dead:
            del tab.tracks[t]
            self.hist.pop(t, None)
        for t in tab.tracks:
            ev.setdefault(t, 'nomask')
        dd = {x.tid: x for x in dets}
        for t, e in ev.items():
            x = dd.get(t)
            r = dict(stamp=stamp, tid=t, event=e, has_mask=int(x is not None), mask_px=x.mask_px if x else 0, n_pts=0, n_in_mask=0, v_top=-1, v_second=-1,
                     centre_src='mask' if x else 'none')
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
        fr.update(n_tracks=len(tab.tracks), n_det=len(dets), n_pts=0, n_births=len(births), n_split_births=0, n_absorbed=0, n_confirmed=len(newly),
                  n_tentative=sum(1 for tr in tab.tracks.values() if not tr.confirmed), n_merge_masks=0, n_seeded=0, n_dead=len(dead), ms_seed=0.0,
                  ms_total=1000 * (time.time() - t0))
        return ST.FrameOut(stamp, dets, readings, rows, fr, dead, [(j, kinfo[j]['pts']) for j in kept], [], None, None)
