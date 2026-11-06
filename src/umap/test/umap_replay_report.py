#!/usr/bin/env python3
"""Old-vs-new detector table from umap_replay outputs (and the live detections.csv of the original run).

usage: umap_replay_report.py RUN_DIR LABEL=REPLAY_DIR [LABEL=REPLAY_DIR ...]
  RUN_DIR      Arena run dir with csv/{gt,camera_optical}.csv and scene.yaml
  REPLAY_DIR   umap_replay output (detections.csv, frames.csv); one column per LABEL
Also prints, per range, the matched pedestrian box width / thickness and the tracker radius
clamp(0.5*max(width, thickness), 0.2, 0.8) derived from the raw box (scot_tracker, TrackStoreParams radius_min/max).
Hit logic = analysis/hit_rate_by_range.py (nearest detection < 0.6 m of the GT pedestrian, ped inside the camera FOV
and < 7.5 m), reported per 1 m range bin for 'all' frames and for frames with a free line of sight (LOS) to the
pedestrian (segment camera->ped not crossing an occluder polygon, polygons grown by the ped radius).
False detections per frame: detections that match no pedestrian (< 0.6 m) split into occluder (< 0.6 m from an
occluder polygon), floor (box centre < 0.15 m above ground), near-ped (0.6-1.5 m from a ped: fragments), other
(in the Arena scenes: the map boundary wall at y ~ 24, i.e. real static structure, >= 12 m from the pedestrians).
"""
import csv, math, sys
from pathlib import Path
import numpy as np
import yaml

HF = math.radians(43.5)
rd = lambda p: list(csv.DictReader(open(p)))


def seg_hits_poly(a, b, poly, grow):
    xs = [p[0] for p in poly]; ys = [p[1] for p in poly]
    x0, x1, y0, y1 = min(xs) - grow, max(xs) + grow, min(ys) - grow, max(ys) + grow  # axis-aligned boxes in the scenes
    # slab test
    t0, t1 = 0.0, 1.0
    d = (b[0] - a[0], b[1] - a[1])
    for lo, hi, a_, d_ in ((x0, x1, a[0], d[0]), (y0, y1, a[1], d[1])):
        if abs(d_) < 1e-9:
            if a_ < lo or a_ > hi: return False
        else:
            ta, tb = (lo - a_) / d_, (hi - a_) / d_
            if ta > tb: ta, tb = tb, ta
            t0, t1 = max(t0, ta), min(t1, tb)
            if t0 > t1: return False
    return True


def dist_to_box(p, poly):
    xs = [q[0] for q in poly]; ys = [q[1] for q in poly]
    dx = max(min(xs) - p[0], 0, p[0] - max(xs)); dy = max(min(ys) - p[1], 0, p[1] - max(ys))
    return math.hypot(dx, dy)


def load(run, det_csv, frames_csv=None):
    run = Path(run)
    sc = yaml.safe_load(open(run / 'scene.yaml'))
    off = sc['arena']['offset']
    occ = [[(x + off[0], y + off[1]) for x, y in o['polygon']] for o in sc.get('occluders', [])]
    gt = rd(run / 'csv/gt.csv')
    C = np.array([[float(r['t']), float(r['x']), float(r['y']), float(r['yaw'])] for r in rd(run / 'csv/camera_optical.csv')])
    det = {}
    for r in rd(det_csv):
        det.setdefault(round(float(r['t']), 3), []).append((float(r['x']), float(r['y']), float(r['z']), float(r['width']), float(r['thickness'])))
    G = {P: np.array([[float(r['t']), float(r['x']), float(r['y'])] for r in gt if r['id'] == P]) for P in sorted({r['id'] for r in gt})}
    t_lo = max(g[0, 0] for g in G.values()); t_hi = min(g[-1, 0] for g in G.values())
    if frames_csv:
        frames = [round(float(r['t']), 3) for r in rd(frames_csv)]
    else:  # live run: frames without detections are not logged; use the replay frame list of the same bag instead
        frames = None
    return occ, G, C, det, frames, (t_lo, t_hi)


def analyse(run, det_csv, frames_csv, frame_times=None):
    occ, G, C, det, frames, (t_lo, t_hi) = load(run, det_csv, frames_csv)
    if frames is None: frames = frame_times
    frames = [t for t in frames if t_lo <= t <= t_hi]
    hit = {}
    geo = {}
    cats = dict(ped=0, occluder=0, floor=0, near_ped=0, other=0)
    for t in frames:
        c = C[np.argmin(abs(C[:, 0] - t))]
        gp = {P: np.array([np.interp(t, g[:, 0], g[:, 1]), np.interp(t, g[:, 0], g[:, 2])]) for P, g in G.items()}
        dets = det.get(t, [])
        for P in ('101', '102'):
            if P not in gp: continue
            g = gp[P]; d = g - c[1:3]; rg = math.hypot(*d)
            b = (math.atan2(d[1], d[0]) - c[3] + math.pi) % (2 * math.pi) - math.pi
            if abs(b) > HF - 0.05 or rg > 7.5: continue
            los = not any(seg_hits_poly(c[1:3], g, o, 0.25) for o in occ)
            dd = [(math.hypot(x - g[0], y - g[1]), w, th) for x, y, z, w, th in dets]
            e = min([q[0] for q in dd] or [9e9])
            k = int(rg)
            for key in (('all', k), ('los', k)):
                if key[0] == 'los' and not los: continue
                a = hit.setdefault(key, [0, 0]); a[0] += 1; a[1] += e < 0.6
            if e < 0.6 and key[0] == 'los': geo.setdefault(k, []).append(min(dd)[1:])
        for x, y, z, w, th in dets:
            if any(math.hypot(x - g[0], y - g[1]) < 0.6 for g in gp.values()): cats['ped'] += 1
            elif any(dist_to_box((x, y), o) < 0.6 for o in occ): cats['occluder'] += 1
            elif z < 0.15: cats['floor'] += 1
            elif any(math.hypot(x - g[0], y - g[1]) < 1.5 for g in gp.values()): cats['near_ped'] += 1
            else: cats['other'] += 1
    return hit, cats, len(frames), geo


def main(run, *specs):
    run = Path(run)
    res = {}
    for sp in specs:
        label, d = sp.split('=', 1)
        res[label] = analyse(run, Path(d) / 'detections.csv', Path(d) / 'frames.csv')
    for sel, title in (('all', 'all frames with ped in FOV'), ('los', 'free line of sight only')):
        print(f'\nHit rate by range, crossers 101+102, {title}')
        print('  range      n   ' + '  '.join('%-10s' % l for l in res))
        ks = sorted({k for r in res.values() for (s_, k) in r[0] if s_ == sel})
        for k in ks:
            n = max(r[0].get((sel, k), [0])[0] for r in res.values())
            cells = []
            for name in res:
                nn, h = res[name][0].get((sel, k), [0, 0])
                cells.append('%-10s' % (('%.2f' % (h / nn)) if nn else '-'))
            print('  %d-%d m %4d   %s' % (k, k + 1, n, '  '.join(cells)))
    print('\nDetections per frame by category (frames inside the GT time span)')
    print('  variant       frames   ped   occluder  floor  near-ped(0.6-1.5m)  other(map wall)  total')
    for name, (hit, cats, nf, geo) in res.items():
        tot = sum(cats.values())
        print('  %-12s %6d %6.2f %8.2f %6.2f %12.2f %16.2f %8.2f' % (name, nf, *(cats[k] / nf for k in ('ped', 'occluder', 'floor', 'near_ped', 'other')), tot / nf))
    print('\nMatched pedestrian box (free LOS), per range: median [p10-p90] of width, thickness and tracker radius')
    print('  GT: pedsim footprint radius 0.25 m (diameter 0.5 m); tracker radius = clamp(0.5*max(width,thickness), 0.2, 0.8)')
    for name, (hit, cats, nf, geo) in res.items():
        print('  ' + name)
        for k in sorted(geo):
            w = np.array([g[0] for g in geo[k]]); th = np.array([g[1] for g in geo[k]])
            rad = np.clip(0.5 * np.maximum(w, th), 0.2, 0.8)
            q = lambda a: '%.2f [%.2f-%.2f]' % (np.median(a), np.percentile(a, 10), np.percentile(a, 90))
            print('    %d-%d m n=%3d  width %-18s thickness %-18s radius %s' % (k, k + 1, len(w), q(w), q(th), q(rad)))


if __name__ == '__main__':
    main(*sys.argv[1:])
