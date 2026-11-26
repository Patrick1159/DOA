#!/usr/bin/env python3
"""Offline calibration of rematch/cos_thresh (plan .planning/2026-11-26-rematch/plan.md §4 A4).

usage: rematch_calib.py RUN_DIR [RUN_DIR ...] [--out DIR] [--match-m 0.5] [--all-rows]
       rematch_calib.py --selftest

Per run dir reads
  <run>/kf_log/rematch_cands.csv.gz   (also accepted: <run>/rematch_cands.csv.gz) one row per (candidate, target) pair that passed the reach disk.
        Planned columns: stamp,cand_coarse_id,cand_kind,target_fine_id,target_where,gap_s,dist_xy,reach_r,cos,feat_ok,accepted
        REQUIRED EXTRA columns (positions in the odom frame, same frame as the GT): target_x,target_y (the target's posterior position at its last update,
        time = stamp - gap_s) and cand_x,cand_y (the candidate's measured position at stamp).
  <run>/**/csv/gt.csv                 GT pedestrian poses (found by glob; Arena layout <run>/data/<scene>__lit/scot_v2/run_<seed>/csv/gt.csv): columns t, id, x, y.
        Frame check (A4, measured): GT and kf_log share the odom frame and the same clock (stamp == t), no transform needed; --dx/--dy/--dt exist only as an escape hatch.

Labelling: target and candidate are mapped to the nearest GT pedestrian (linear interpolation of the GT at the respective time) if it is closer than
--match-m (0.5 m); pair = SAME when both map to the same GT id, DIFFERENT when to different ids, unlabeled (dropped, counted) otherwise.
Only rows with feat_ok == 1 are used. One record per (run, cand_coarse_id, target_fine_id); it is labelled and scored with its first row (earliest
decision) and, separately, with its last row.
Output (stdout + <out>/rematch_calib.json + <out>/rematch_calib_hist.png): n_same, n_diff, AUC (P(cos_same > cos_diff), ties 1/2), equal-error
threshold (the cos where the share of SAME pairs below it equals the share of DIFFERENT pairs at or above it). n_same < 10 => provisional.
"""
import argparse, gzip, json, os, sys, tempfile
import numpy as np

EXTRA = ("target_x", "target_y", "cand_x", "cand_y")


def read_csv_gz(path):
    import csv
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        return list(csv.DictReader(f))


def find_cands(run):
    for p in (os.path.join(run, "kf_log", "rematch_cands.csv.gz"), os.path.join(run, "rematch_cands.csv.gz")):
        if os.path.exists(p):
            return p
    import glob
    g = sorted(glob.glob(os.path.join(run, "**", "kf_log", "rematch_cands.csv.gz"), recursive=True))
    if g:
        return g[0]
    raise FileNotFoundError("no rematch_cands.csv.gz under %s" % run)


def find_gt(run):
    import glob
    c = [os.path.join(run, "csv", "gt.csv")] + sorted(glob.glob(os.path.join(run, "**", "csv", "gt.csv"), recursive=True))
    for p in c:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("no csv/gt.csv under %s" % run)


class GT:
    def __init__(self, path):
        rows = read_csv_gz(path)
        idk = "id" if "id" in rows[0] else "gt_id"
        self.tr = {}
        for r in rows:
            self.tr.setdefault(int(float(r[idk])), []).append((float(r["t"]), float(r["x"]), float(r["y"])))
        for i in self.tr:
            a = np.array(sorted(set(self.tr[i])))  # gt.csv may repeat rows
            self.tr[i] = (a[:, 0], a[:, 1:3])

    def nearest(self, t, x, y, max_d, amb_m=0.0):
        """id of the nearest GT pedestrian within max_d, or None. With amb_m > 0 the label is dropped (None) when the 2nd-nearest ped is less than
        amb_m farther than the nearest (peds walking in a tight group make nearest-GT labelling ambiguous)."""
        ds = []
        for i, (ts, xy) in self.tr.items():
            if t < ts[0] - 0.2 or t > ts[-1] + 0.2:
                continue
            ds.append((float(np.hypot(np.interp(t, ts, xy[:, 0]) - x, np.interp(t, ts, xy[:, 1]) - y)), i))
        ds.sort()
        if not ds or ds[0][0] >= max_d:
            return None
        if amb_m > 0 and len(ds) > 1 and ds[1][0] - ds[0][0] < amb_m:
            return None
        return ds[0][1]


def collect(runs, match_m, all_rows, dx=0.0, dy=0.0, dt=0.0, amb_m=0.0):
    """returns pair records (dicts). Per unique (run, cand, target) pair both the first and the last row are labelled.
    With all_rows every row is one record (mode 'all')."""
    recs, stats = [], dict(rows=0, no_feat=0, unlabeled_pairs=0, pairs=0)
    for run in runs:
        rows = read_csv_gz(find_cands(run))
        if rows and any(c not in rows[0] for c in EXTRA):
            raise SystemExit("rematch_cands.csv.gz of %s lacks the columns %s; extend the C++ log" % (run, ", ".join(EXTRA)))
        gt = GT(find_gt(run))
        name = os.path.basename(run.rstrip("/"))
        groups = {}
        for r in rows:
            stats["rows"] += 1
            if int(float(r["feat_ok"])) != 1:
                stats["no_feat"] += 1
                continue
            groups.setdefault((r["cand_coarse_id"], r["target_fine_id"]), []).append(r)

        def lab(r):
            t = float(r["stamp"]) + dt
            gi = gt.nearest(t - float(r["gap_s"]), float(r["target_x"]) + dx, float(r["target_y"]) + dy, match_m, amb_m)
            gj = gt.nearest(t, float(r["cand_x"]) + dx, float(r["cand_y"]) + dy, match_m, amb_m)
            return gi, gj
        for (c, tg), rs in groups.items():
            stats["pairs"] += 1
            f, l = rs[0], rs[-1]
            gi, gj = lab(f)
            li, lj = lab(l)
            rec = dict(run=name, cand=int(c), target=int(tg), where=f["target_where"], kind=f["cand_kind"], n_rows=len(rs),
                       gap=float(f["gap_s"]), dist=float(f["dist_xy"]), t_first=float(f["stamp"]), t_last=float(l["stamp"]),
                       cos_first=float(f["cos"]), cos_last=float(l["cos"]), gt_target=gi, gt_cand=gj, gt_target_last=li, gt_cand_last=lj,
                       label_first=None if gi is None or gj is None else ("same" if gi == gj else "diff"),
                       label_last=None if li is None or lj is None else ("same" if li == lj else "diff"))
            if rec["label_first"] is None:
                stats["unlabeled_pairs"] += 1
            recs.append(rec)
    return recs, stats


def split(recs, which):
    """which: 'first' | 'last'. returns same, diff arrays of cos (unlabeled dropped)."""
    s, d = [], []
    for r in recs:
        lab = r["label_" + which]
        if lab == "same": s.append(r["cos_" + which])
        elif lab == "diff": d.append(r["cos_" + which])
    return np.array(s), np.array(d)


def auc(same, diff):
    if len(same) == 0 or len(diff) == 0:
        return float("nan")
    s = same[:, None]; d = diff[None, :]
    return float(((s > d).sum() + 0.5 * (s == d).sum()) / (len(same) * len(diff)))


def eer_threshold(same, diff):
    """accept iff cos >= thr. FNR(thr) = share of same with cos < thr; FPR(thr) = share of diff with cos >= thr. Returns (thr, fnr, fpr) at min |FNR-FPR|."""
    if len(same) == 0 or len(diff) == 0:
        return float("nan"), float("nan"), float("nan")
    cands = np.unique(np.concatenate([same, diff]))
    best = None
    for thr in cands:
        fnr = float((same < thr).mean()); fpr = float((diff >= thr).mean())
        if best is None or abs(fnr - fpr) < best[0] - 1e-12:
            best = (abs(fnr - fpr), float(thr), fnr, fpr)
    return best[1], best[2], best[3]


def histogram(same, diff, thr, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.5))
    bins = np.linspace(-0.2, 1.0, 49)
    if len(diff):
        ax.hist(diff, bins=bins, alpha=0.6, label="different (n=%d)" % len(diff), color="tab:red")
    if len(same):
        ax.hist(same, bins=bins, alpha=0.6, label="same (n=%d)" % len(same), color="tab:green")
    if np.isfinite(thr):
        ax.axvline(thr, color="k", ls="--", label="EER thr %.3f" % thr)
    ax.set_xlabel("cosine similarity (DINO)"); ax.set_ylabel("pairs"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def report(recs, stats, out):
    os.makedirs(out, exist_ok=True)
    res = dict(stats)
    for w in ("first", "last"):
        same, diff = split(recs, w)
        thr, fnr, fpr = eer_threshold(same, diff)
        res[w] = dict(n_same=int(len(same)), n_diff=int(len(diff)), auc=auc(same, diff), eer_threshold=thr, eer_fnr=fnr, eer_fpr=fpr,
                      provisional=bool(len(same) < 10 or len(diff) < 10))
        histogram(same, diff, thr, os.path.join(out, "rematch_calib_hist_%s.png" % w))
        if res[w]["provisional"]:
            print("PROVISIONAL (%s row): fewer than 10 same or different pairs; the threshold is not reliable" % w)
    json.dump(dict(summary=res, pairs=recs), open(os.path.join(out, "rematch_calib.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))
    print("%-22s %5s %5s %-5s %5s %5s %6s %6s %8s %8s %-5s" % ("run", "cand", "tgt", "where", "gap", "dist", "cosF", "cosL", "gt_tgt", "gt_cand", "same?"))
    for r in recs:
        print("%-22s %5d %5d %-5s %5.2f %5.2f %6.3f %6.3f %8s %8s %-5s" % (r["run"][:22], r["cand"], r["target"], r["where"], r["gap"], r["dist"],
              r["cos_first"], r["cos_last"], r["gt_target"], r["gt_cand"], r["label_first"]))
    return res


def selftest():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(d + "/csv"); os.makedirs(d + "/kf_log")
        # two peds walking apart on straight lines, t = 0..20
        with open(d + "/csv/gt.csv", "w") as f:
            f.write("t,id,x,y\n")
            for t in np.arange(0, 20.01, 0.1):
                f.write("%.3f,1,%.3f,0.0\n" % (t, 0.5 * t)); f.write("%.3f,2,%.3f,5.0\n" % (t, 0.5 * t))
        nsame = ndiff = 0
        with gzip.open(d + "/kf_log/rematch_cands.csv.gz", "wt") as f:
            f.write("stamp,cand_coarse_id,cand_kind,target_fine_id,target_where,gap_s,dist_xy,reach_r,cos,feat_ok,accepted,target_x,target_y,cand_x,cand_y\n")
            for k in range(120):
                t = 5.0 + 0.1 * k; gap = 2.0; same = k % 2 == 0
                tgt_ped = 1; cand_ped = 1 if same else 2
                tx, ty = 0.5 * (t - gap), 0.0
                cx, cy = 0.5 * t, 0.0 if cand_ped == 1 else 5.0
                cos = rng.normal(0.8, 0.08) if same else rng.normal(0.4, 0.1)
                f.write("%.6f,%d,probation,7,pool,%.2f,1.0,2.0,%.4f,1,0,%.3f,%.3f,%.3f,%.3f\n" % (t, 100 + k, gap, cos, tx, ty, cx, cy))
                nsame += same; ndiff += (not same)
            # one row without features and one far from any ped: must be dropped
            f.write("5.0,900,probation,7,pool,2.0,1.0,2.0,0.99,0,0,0,0,0,0\n")
            f.write("5.0,901,probation,7,pool,2.0,1.0,2.0,0.10,1,0,50,50,60,60\n")
        recs, st = collect([d], 0.5, False)
        s, dd = split(recs, "first")
        assert len(s) == nsame and len(dd) == ndiff, (len(s), len(dd), nsame, ndiff)
        assert st["no_feat"] == 1 and st["unlabeled_pairs"] == 1, st
        res = report(recs, st, d + "/out")["first"]
        assert res["auc"] > 0.95, res
        assert 0.5 < res["eer_threshold"] < 0.7, res
        assert os.path.getsize(d + "/out/rematch_calib_hist_first.png") > 1000
    print("selftest OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--out", default=".")
    ap.add_argument("--match-m", type=float, default=0.5)
    ap.add_argument("--all-rows", action="store_true", help="(unused; first and last row of every pair are always both reported)")
    ap.add_argument("--amb-m", type=float, default=0.0, help="drop a label when the 2nd-nearest GT ped is < this much farther than the nearest (default 0 = off)")
    ap.add_argument("--dx", type=float, default=0.0); ap.add_argument("--dy", type=float, default=0.0); ap.add_argument("--dt", type=float, default=0.0)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.runs:
        ap.error("give at least one run dir")
    recs, st = collect(a.runs, a.match_m, a.all_rows, a.dx, a.dy, a.dt, a.amb_m)
    report(recs, st, a.out)


if __name__ == "__main__":
    main()
