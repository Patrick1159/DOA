"""
segviz: debug image of the segmentation-first front end (ROS-free; used by segfirst_node.py with ~viz true and by segfirst_offline.py --viz-dir).

draw_viz(bgr, viz, info, latched) -> bgr8 image of the same size as the frame:
  * each exclusive segment that votes this frame (SegFirstCore keeps it after range / ground / size filters and the exclusive partition) is alpha-blended in its track's
    colour (stable per track id), drawn from the stride-4 grid it lives on, upsampled by nearest neighbour (blocky edges of 4 px are the data, not a drawing error);
    outline: solid for a confirmed track, thin dashed for a tentative one (tentative tracks publish nothing), thick solid + "M" for a latched (dynamic) track;
    a segment without a track (the points inside it belong to several tracks: merge, nobody claims it) is drawn grey, label "mrg";
  * label at the segment centre: track id ("7"), "7?" for tentative, "7 M" for latched;
  * tracked points: dots in their track's colour (dark ring); points lost this frame (KLT / forward-backward / no depth) as small x at their previous position;
  * NOT drawn: masks the core dropped (range / ground / size filters = background, nested masks removed by the exclusive partition); they never reach the vote;
  * header bar: stamp, raw masks / segments / tracks (confirmed c, tentative t) / points, worker ms.
"""
import colorsys

import cv2
import numpy as np

ALPHA = 0.40
GREY = (150, 150, 150)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def track_colour(tid):
    """BGR colour, stable per track id (golden-ratio hue walk, fixed saturation / value so every id is readable on the grey-ish Gazebo floor)."""
    h = (tid * 0.61803398875) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.85, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def _text(img, s, org, colour, scale=0.5, thick=1):
    cv2.putText(img, s, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, colour, thick, cv2.LINE_AA)


def _place(arr, g, off, H, W):
    """arr (gh, gw[, c]) on the stride-g grid whose cell (i, j) is centred on pixel (off + g*i, off + g*j) -> (H, W[, c]) by nearest neighbour (cell (0, 0) starts at pixel off - g/2)."""
    up = cv2.resize(arr, (arr.shape[1] * g, arr.shape[0] * g), interpolation=cv2.INTER_NEAREST)
    sh = off - g // 2
    out = np.zeros((H, W) + arr.shape[2:], arr.dtype)
    h = min(up.shape[0], H - sh)
    w = min(up.shape[1], W - sh)
    if h > 0 and w > 0:
        out[sh:sh + h, sh:sh + w] = up[:h, :w]
    return out


def _dashed(img, pts, colour, thick=1, on=4, off=4):
    n = len(pts)
    i = 0
    while i < n:
        seg = pts[i:i + on + 1]
        if len(seg) > 1:
            cv2.polylines(img, [seg], False, colour, thick, cv2.LINE_AA)
        i += on + off


def draw_viz(bgr, viz, info, latched=()):
    """bgr (H, W, 3) uint8 RGB frame as BGR (not modified); viz = FrameOut.viz; info dict: stamp, n_masks_raw, n_segments, n_confirmed, n_tentative, n_pts, ms_worker (+ ms_sam optional);
    latched = track ids the coarse tracker has latched as dynamic."""
    H, W = bgr.shape[:2]
    g, off = viz['grid']
    out = bgr.copy()
    conf = viz['confirmed']
    segs = [(tid, sel) for _, sel, tid in viz['segs'] if sel.any()]
    # one blend for all segments, built on the grid: colour grid -> upsampled layer + cover mask
    if segs:
        gh, gw = segs[0][1].shape
        cg = np.zeros((gh, gw, 3), np.uint8)
        mg = np.zeros((gh, gw), np.uint8)
        for tid, sel in segs:
            cg[sel] = GREY if tid < 0 else track_colour(tid)
            mg[sel] = 1
        layer, covered = _place(cg, g, off, H, W), _place(mg, g, off, H, W)
        cv2.copyTo(cv2.addWeighted(out, 1 - ALPHA, layer, ALPHA, 0), covered, out)
    # outlines (found on the grid, scaled up to the cell centres) and labels
    for tid, sel in segs:
        col = GREY if tid < 0 else track_colour(tid)
        pad = cv2.copyMakeBorder(sel.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        cnts, _ = cv2.findContours(pad, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        is_lat = tid in latched
        is_conf = tid >= 0 and conf.get(tid, False)
        for c in cnts:
            if len(c) < 3:
                continue
            c = ((c.reshape(-1, 2) - 1) * g + off).astype(np.int32).reshape(-1, 1, 2)
            if is_lat:
                cv2.polylines(out, [c], True, (0, 0, 0), 5, cv2.LINE_AA)
                cv2.polylines(out, [c], True, col, 3, cv2.LINE_AA)
            elif is_conf:
                cv2.polylines(out, [c], True, col, 2, cv2.LINE_AA)
            else:
                _dashed(out, c, col, 1)
        ys, xs = np.nonzero(sel)
        cx, cy = int(np.median(xs)) * g + off, int(np.median(ys)) * g + off
        lab = 'mrg' if tid < 0 else ('%d M' % tid if is_lat else ('%d' % tid if is_conf else '%d?' % tid))
        _text(out, lab, (max(cx - 10, 0), cy), (255, 255, 255), 0.55, 2 if is_lat else 1)
    # points
    pts, ptid = viz['pts'], viz['ptid']
    for (u, v), t in zip(pts, ptid):
        c = (int(round(u)), int(round(v)))
        cv2.circle(out, c, 3, (0, 0, 0), -1)
        cv2.circle(out, c, 2, track_colour(int(t)), -1)
    fail = viz.get('fail')
    if fail is not None:
        for (u, v), t in zip(*fail):
            c = (int(round(u)), int(round(v)))
            col = track_colour(int(t))
            for d in ((-2, -2, 2, 2), (-2, 2, 2, -2)):
                cv2.line(out, (c[0] + d[0], c[1] + d[1]), (c[0] + d[2], c[1] + d[3]), col, 1)
    # header
    cv2.rectangle(out, (0, 0), (W, 18), (0, 0, 0), -1)
    ms = ''
    if info.get('ms_worker') is not None:
        ms = 'worker %.0f ms' % info['ms_worker']
    if info.get('ms_sam') is not None and info['ms_sam'] == info['ms_sam']:
        ms += ' (sam %.0f)' % info['ms_sam']
    line = 't=%.3f  raw %d  seg %d  trk %dc/%dt  lat %d  pts %d  %s' % (info['stamp'], info['n_masks_raw'], info['n_segments'], info['n_confirmed'], info['n_tentative'],
                                                                        len([t for t in conf if t in latched]), info['n_pts'], ms)
    cv2.putText(out, line, (4, 13), FONT, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def info_from_frame(fr, ms_sam=None):
    """info dict of draw_viz from FrameOut.frame (n_confirmed there counts the tracks confirmed this frame, so the confirmed total is n_tracks - n_tentative)."""
    return dict(stamp=fr['stamp'], n_masks_raw=fr['n_masks_raw'], n_segments=fr['n_segments'], n_confirmed=fr['n_tracks'] - fr['n_tentative'], n_tentative=fr['n_tentative'],
                n_pts=fr['n_pts'], ms_worker=fr['ms_total'], ms_sam=ms_sam)
