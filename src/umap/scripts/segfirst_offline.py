#!/usr/bin/env python3
"""
segfirst_offline: smoke driver of the segfirst core on saved frames and masks, without ROS and without a GPU (impl_plan.md S3).

usage: segfirst_offline.py WORK_DIR OUT_DIR [--viz-dir D [--viz-every K] [--viz-from IDX]] [--max-frames N] [--no-plane] [--no-exclusive] [--min-conf C] [--n-init N] [--no-absorb] [--rgb-dir D] [--depth-dir D]
WORK_DIR = .planning/2026-11-25-segfirst/work (dev/{rgb,depth}/%06d.png unless --rgb-dir / --depth-dir are given, frames.csv, seg_full/masks/%06d.npz with packbits masks as written by seg_stage.py).
Camera = the dev bag's (config/rosbag_v11_base_vel_dyn.yaml), depth range 4.5 m (= max_dist / depth_factor), identity TF (the dev-bag camera is static), MAX_TRACKER_AGE 0.7.
The ground plane is not available without TF: it is estimated once from frame 0 (RANSAC on the lifted depth grid, normal close to the optical -y axis); --no-plane skips it.
The frames are used in index order; frames with a missing image or mask are skipped. Timings are laptop CPU, indicative only, and exclude FastSAM.
NOT a measurement: the feasibility study is the measurement.
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import segtrack as ST  # noqa: E402
import segviz  # noqa: E402

CAM = dict(fx=605.3289184570312, fy=603.8843994140625, cx=325.57720947265625, cy=242.66864013671875)
ZMAX = ST.zmax_from_params(4500.0, 1000.0)
MAX_AGE = 0.7


def estimate_plane(d, iters=600, tol=0.03, seed=0):
    """RANSAC floor plane from the stride-8 depth grid in the camera frame: returns Plane(up, t_z) with up . (0, -1, 0) > 0 and height = up . p + t_z, or None."""
    H, W = d.shape
    vv, uu = np.mgrid[2:H:8, 2:W:8]
    z = d[vv, uu]
    ok = np.isfinite(z) & (z > 0.5) & (z < ZMAX)
    P = np.stack([(uu - CAM['cx']) * z / CAM['fx'], (vv - CAM['cy']) * z / CAM['fy'], z], -1)[ok]
    if len(P) < 200:
        return None
    rng = np.random.RandomState(seed)
    best, bn = None, 0
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        if n[1] > 0:
            n = -n
        if n @ np.array([0.0, -1.0, 0.0]) < 0.8:                  # the floor normal is within ~37 degrees of the camera's up
            continue
        cnt = int((np.abs((P - a) @ n) < tol).sum())
        if cnt > bn:
            best, bn = (n, -n @ a), cnt
    if best is None or bn < 100:
        return None
    return ST.Plane(best[0], float(best[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('work')
    ap.add_argument('out')
    ap.add_argument('--max-frames', type=int, default=10 ** 9)
    ap.add_argument('--no-plane', action='store_true')
    ap.add_argument('--no-exclusive', action='store_true', help='switch the exclusive partition (plan section 12) off: overlapping masks vote, seed, claim and birth (smoke run1)')
    ap.add_argument('--min-conf', type=float, default=0.0, help='drop FastSAM masks with confidence < C before the core (the npz files carry conf per mask)')
    ap.add_argument('--n-init', type=int, default=ST.N_INIT, help='F1: claims (birth included) before a track is confirmed and publishes; 1 = pre-F1 behaviour')
    ap.add_argument('--no-absorb', action='store_true', help='switch F2 (fragment absorption at birth) off')
    ap.add_argument('--viz-dir', default=None, help='write the debug image (segviz.draw_viz) of every K-th frame as PNG here and print its draw time; the core output is identical')
    ap.add_argument('--viz-every', type=int, default=10)
    ap.add_argument('--viz-from', type=int, default=0, help='first frame index (frames.csv idx) that may be drawn')
    ap.add_argument('--rgb-dir', default=None)
    ap.add_argument('--depth-dir', default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    F = pd.read_csv(os.path.join(a.work, 'frames.csv'))
    F = F[F.kind == 'rgb'].reset_index(drop=True)
    core = ST.SegFirstCore(CAM['fx'], CAM['fy'], CAM['cx'], CAM['cy'], ZMAX, max_track_age=MAX_AGE, exclusive=not a.no_exclusive, n_init=a.n_init, absorb=not a.no_absorb)
    logs = ST.SegLogs(a.out)
    plane = None
    I3 = (np.eye(3), np.zeros(3))
    n_done = n_skip = 0
    seen_dead, reused, birth_ids = set(), [], []
    rows_all, frame_rows = [], []
    segs_log = {}
    passed, readings_n = set(), 0
    viz_ms = []
    for r in F.itertuples():
        if n_done >= a.max_frames:
            break
        rp = os.path.join(a.rgb_dir or os.path.join(a.work, 'dev', 'rgb'), '%06d.png' % r.idx)
        dp = os.path.join(a.depth_dir or os.path.join(a.work, 'dev', 'depth'), '%06d.png' % r.depth_idx)
        mp = os.path.join(a.work, 'seg_full', 'masks', '%06d.npz' % r.idx)
        if not (os.path.exists(rp) and os.path.exists(dp) and os.path.exists(mp)):
            n_skip += 1
            continue
        gray = cv2.cvtColor(cv2.imread(rp, cv2.IMREAD_COLOR), cv2.COLOR_BGR2GRAY)
        d = cv2.imread(dp, cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
        z = np.load(mp)
        m = np.unpackbits(z['m'], axis=2)[:, :, :gray.shape[1]].astype(bool) if int(z['shape'][0]) else np.zeros((0,) + gray.shape, bool)
        orig = np.arange(len(m))
        if a.min_conf > 0 and len(m):
            sel_c = z['conf'] >= a.min_conf
            m, orig = m[sel_c], orig[sel_c]
        if plane is None and n_done == 0 and not a.no_plane:
            plane = estimate_plane(d)
            print('plane (camera frame): %s' % (None if plane is None else 'up=%s t_z=%.3f (camera %.2f m above the floor)' % (np.round(plane.up, 3), plane.t_z, plane.t_z)))
        draw = a.viz_dir is not None and n_done % a.viz_every == 0 and r.idx >= a.viz_from
        core.want_viz = draw
        out = core.process(float(r.stamp), gray, d, ST.NumpyMasks(m), I3, plane)
        logs.write(out)
        if draw:
            os.makedirs(a.viz_dir, exist_ok=True)
            im_ = cv2.imread(rp, cv2.IMREAD_COLOR)
            t_v = time.time()
            vis = segviz.draw_viz(im_, out.viz, segviz.info_from_frame(out.frame), passed)
            viz_ms.append(1000 * (time.time() - t_v))
            cv2.imwrite(os.path.join(a.viz_dir, 'viz_%06d.png' % r.idx), vis)
        segs_log[int(r.idx)] = [int(orig[j]) for j, _ in out.segs]       # original npz mask indices of the segments, outermost first
        n_done += 1
        for row in out.rows:
            if row['tid'] in seen_dead:
                reused.append(row['tid'])
            if row['event'] == 'dead':
                seen_dead.add(row['tid'])
            if row['event'] in ('birth', 'split_birth'):
                birth_ids.append(row['tid'])
        for t, (v, S, n) in out.readings.items():
            readings_n += 1
            if float(v @ np.linalg.solve(S, v)) >= 11.34:
                passed.add(t)
        rows_all += out.rows
        frame_rows.append(out.frame)
    logs.close()
    if viz_ms:
        print('viz: %d images in %s, draw time median %.1f ms, max %.1f ms (laptop CPU, drawing only)' % (len(viz_ms), a.viz_dir, np.median(viz_ms), max(viz_ms)))
    with open(os.path.join(a.out, 'segs.json'), 'w') as f:
        json.dump(segs_log, f)
    fr = pd.DataFrame(frame_rows)
    tr = pd.DataFrame(rows_all)
    ev = tr.event.value_counts().to_dict() if len(tr) else {}
    ms_cols = ['ms_stats', 'ms_part', 'ms_klt', 'ms_assoc', 'ms_seed', 'ms_vel', 'ms_total']
    summ = dict(
        frames_processed=n_done, exclusive=not a.no_exclusive, n_init=a.n_init, absorb=not a.no_absorb, absorbed=int(fr.n_absorbed.sum()), confirmed=int(fr.n_confirmed.sum()), min_conf=a.min_conf, frames_skipped_missing_input=n_skip, interpreter=sys.executable, depth_range_m=ZMAX,
        plane='none' if plane is None else dict(up=[float(x) for x in plane.up], t_z=plane.t_z),
        tracks_born=len(birth_ids), births=int(fr.n_births.sum()), split_births=int(fr.n_split_births.sum()), merge_masks_total=int(fr.n_merge_masks.sum()),
        frames_with_merge=int((fr.n_merge_masks > 0).sum()), deaths=int(fr.n_dead.sum()), tid_unique_births=len(set(birth_ids)) == len(birth_ids),
        tid_reused_after_death=sorted(set(reused)), events=ev,
        masks_raw_median=float(fr.n_masks_raw.median()), after_range_ground_median=float(fr.n_after_range_ground.median()), after_size_median=float(fr.n_after_size.median()),
        tracks_per_frame_median=float(fr.n_tracks.median()), tracks_per_frame_max=int(fr.n_tracks.max()), det_per_frame_median=float(fr.n_det.median()),
        segments_per_frame_median=float(fr.n_segments.median()), nested_dropped_per_frame_mean=float(fr.n_nested_dropped.mean()),
        points_per_frame_median=float(fr.n_pts.median()), points_per_frame_max=int(fr.n_pts.max()), seeded_per_frame_mean=float(fr.n_seeded.mean()),
        velocity_readings=readings_n, tracks_with_a_reading_over_chi2_3_99=len(passed),
        ms_cpu_laptop={c: dict(median=float(fr[c].median()), p95=float(fr[c].quantile(0.95))) for c in ms_cols})
    with open(os.path.join(a.out, 'smoke_summary.json'), 'w') as f:
        json.dump(summ, f, indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
