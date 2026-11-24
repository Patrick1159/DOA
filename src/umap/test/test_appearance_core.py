"""Unit tests for scripts/appearance_core.py (numpy only; no ROS, torch or CLIP).

Run:  python -m pytest src/umap/test/test_appearance_core.py
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import appearance_core as core  # noqa: E402

SEC = 1000000000


def ns(t):
    return int(round(t * SEC))


# ------------------------------------------------------------------------ ring buffer


def test_stamp_to_ns_exact():
    assert core.stamp_to_ns(12, 345) == 12 * SEC + 345


def test_ring_exact_lookup_and_status():
    r = core.StampRingBuffer(max_age_s=1.0, max_items=100)
    assert r.lookup(ns(1.0)) == (None, core.EMPTY)
    for t in (1.0, 1.1, 1.3):          # 1.2 never received
        r.put(ns(t), "img%.1f" % t)
    assert r.get(ns(1.1)) == "img1.1"
    assert r.get(ns(1.1) + 1) is None                      # exact: 1 ns off is a miss
    assert r.lookup(ns(1.1)) == ("img1.1", core.HIT)
    assert r.lookup(ns(1.2)) == (None, core.MISSING)       # inside covered range
    assert r.lookup(ns(1.5)) == (None, core.FUTURE)
    assert r.lookup(ns(0.5)) == (None, core.EVICTED)


def test_ring_evicts_by_age():
    r = core.StampRingBuffer(max_age_s=1.0, max_items=100)
    for i in range(30):                 # 0 .. 2.9 s at 10 Hz
        r.put(ns(i * 0.1), i)
    assert r.newest() == ns(2.9)
    assert r.oldest() == ns(1.9)        # kept: newest - 1.0 s .. newest
    assert len(r) == 11
    assert r.get(ns(1.8)) is None and r.get(ns(2.0)) == 20


def test_ring_evicts_by_size_smallest_stamp_first():
    r = core.StampRingBuffer(max_age_s=100.0, max_items=3)
    for t in (5, 1, 2, 3, 4):           # out-of-order arrival
        r.put(ns(t), t)
    assert sorted(k // SEC for k in r._items) == [3, 4, 5]


def test_ring_replace_same_stamp():
    r = core.StampRingBuffer()
    r.put(ns(1), "a")
    r.put(ns(1), "b")
    assert len(r) == 1 and r.get(ns(1)) == "b"


def test_ring_time_jump_back_resets():
    r = core.StampRingBuffer(max_age_s=1.0, max_items=100)
    for t in (100.0, 100.1, 100.2):
        r.put(ns(t), t)
    r.put(ns(3.0), "new")               # sim/bag time restarted
    assert len(r) == 1 and r.get(ns(3.0)) == "new" and r.resets == 1
    # small out-of-order step back is NOT a reset
    r2 = core.StampRingBuffer(max_age_s=1.0, max_items=100)
    r2.put(ns(10.0), 1)
    r2.put(ns(9.9), 2)
    assert len(r2) == 2 and r2.resets == 0


def test_resolve_request():
    rgb = core.StampRingBuffer(1.0)
    dep = core.StampRingBuffer(1.0)
    k = ns(2.0)
    assert core.resolve_request(k, rgb, dep, True, 0.0, 0.2) == "wait"       # nothing yet
    assert core.resolve_request(k, rgb, dep, True, 0.3, 0.2) == "no_rgb"     # waited too long
    rgb.put(ns(1.9), "a")
    assert core.resolve_request(k, rgb, dep, True, 0.0, 0.2) == "wait"       # k newer than buffer
    rgb.put(ns(2.1), "c")                                                    # k skipped: never came
    assert core.resolve_request(k, rgb, dep, True, 0.0, 0.2) == "no_rgb"
    rgb.put(k, "b")
    assert core.resolve_request(k, rgb, dep, True, 0.0, 0.2) == "wait"       # depth not yet
    assert core.resolve_request(k, rgb, dep, True, 0.5, 0.2) == "no_depth"
    assert core.resolve_request(k, rgb, dep, False, 0.0, 0.2) == "ready"     # depth not needed
    dep.put(k, "d")
    assert core.resolve_request(k, rgb, dep, True, 0.0, 0.2) == "ready"
    # evicted stamp never waits
    assert core.resolve_request(ns(0.1), rgb, dep, True, 0.0, 0.2) == "no_rgb"


# ------------------------------------------------------------------------- crop + mask


def test_clamp_box_borders():
    assert core.clamp_box(10, 20, 30, 40, 100, 100) == (10, 20, 40, 60)
    assert core.clamp_box(-5, -5, 20, 20, 100, 100) == (0, 0, 15, 15)
    assert core.clamp_box(90, 95, 30, 30, 100, 100) == (90, 95, 100, 100)
    assert core.clamp_box(100, 10, 5, 5, 100, 100) is None      # fully right of image
    assert core.clamp_box(-20, 10, 20, 5, 100, 100) is None     # touches border from outside
    assert core.clamp_box(10, 10, 0, 5, 100, 100) is None


def _rgb(h=100, w=200):
    img = np.zeros((h, w, 3), np.uint8)
    img[..., 0] = np.arange(w, dtype=np.uint8)[None, :]          # column index (blue)
    img[..., 1] = np.arange(h, dtype=np.uint8)[:, None]          # row index (green)
    img[..., 2] = 200
    return img


def test_prepare_crop_content_and_clamp():
    rgb = _rgb()
    crop, why = core.prepare_crop(rgb, (150, 60, 100, 100))      # runs off right+bottom
    assert why == core.OK and crop.shape == (40, 50, 3)
    assert crop[0, 0, 0] == 150 and crop[0, 0, 1] == 60
    crop[:] = 7                                                  # must be a copy
    assert rgb[60, 150, 0] == 150


def test_prepare_crop_invalid_cases():
    rgb = _rgb()
    assert core.prepare_crop(rgb, (500, 500, 20, 20))[1] == core.BAD_BOX
    assert core.prepare_crop(rgb, (195, 10, 20, 50))[1] == core.TOO_SMALL    # 5 px wide left
    assert core.prepare_crop(rgb, (10, 10, 9, 50))[1] == core.TOO_SMALL


def test_depth_to_meters():
    d16 = np.array([[0, 1500, 65535]], np.uint16)
    m = core.depth_to_meters(d16)
    assert np.isnan(m[0, 0]) and m[0, 1] == pytest.approx(1.5) and m[0, 2] == pytest.approx(65.535)
    d32 = np.array([[np.nan, np.inf, -1.0, 2.0]], np.float32)
    m = core.depth_to_meters(d32)
    assert np.isnan(m[0, :3]).all() and m[0, 3] == 2.0


def test_depth_range_masking():
    rgb = _rgb(100, 200)
    depth = np.full((100, 200), 5.0, np.float32)                 # background at 5 m
    depth[20:80, 80:120] = 2.0                                   # person at 2 m
    depth[40, 100] = np.nan                                      # hole
    crop, why = core.prepare_crop(rgb, (60, 10, 80, 80), 1.5, 2.5, depth)
    assert why == core.OK and crop.shape == (80, 80, 3)
    fg = (crop.sum(axis=2) > 0)
    # person occupies rows 20..79 -> crop rows 10..69, cols 80..119 -> crop cols 20..59
    assert fg[10:70, 20:60].sum() == 60 * 40 - 1                 # all but the NaN hole
    assert not fg[:10].any() and not fg[:, :20].any() and not fg[:, 60:].any()
    assert crop[10, 20, 0] == 80 and crop[10, 20, 1] == 20       # pixel values untouched


def test_depth_mask_boundaries_inclusive_and_fill():
    rgb = np.full((20, 20, 3), 100, np.uint8)
    depth = np.full((20, 20), 3.0, np.float32)
    depth[:, 10:] = 3.5
    crop, why = core.prepare_crop(rgb, (0, 0, 20, 20), 2.0, 3.0, depth, fill=127)
    assert why == core.OK
    assert (crop[:, :10] == 100).all() and (crop[:, 10:] == 127).all()   # dmax inclusive


def test_no_foreground_is_invalid():
    rgb = _rgb()
    depth = np.full((100, 200), 5.0, np.float32)
    crop, why = core.prepare_crop(rgb, (10, 10, 50, 50), 1.0, 2.0, depth, min_fg_frac=0.1)
    assert crop is None and why == core.NO_FOREGROUND
    depth[10:20, 10:60] = 1.5                                    # 20 % foreground
    crop, why = core.prepare_crop(rgb, (10, 10, 50, 50), 1.0, 2.0, depth, min_fg_frac=0.1)
    assert why == core.OK


def test_bad_depth_range_means_no_masking():
    rgb = _rgb()
    depth = np.full((100, 200), 5.0, np.float32)
    for dmin, dmax in ((float("nan"), 2.0), (2.0, 1.0), (0.0, 0.0), (1.0, float("inf"))):
        crop, why = core.prepare_crop(rgb, (10, 10, 50, 50), dmin, dmax, depth)
        assert why == core.OK
        assert (crop == rgb[10:60, 10:60]).all()


def test_depth_at_other_resolution():
    rgb = _rgb(100, 200)
    depth = np.full((50, 100), 5.0, np.float32)                  # half resolution
    depth[10:40, 40:60] = 2.0                                    # rgb rows 20..79, cols 80..119
    crop, why = core.prepare_crop(rgb, (60, 10, 80, 80), 1.5, 2.5, depth)
    assert why == core.OK and crop.shape == (80, 80, 3)
    fg = crop.sum(axis=2) > 0
    assert fg[10:70, 20:60].all()
    assert not fg[:10].any() and not fg[70:].any() and not fg[:, :20].any() and not fg[:, 60:].any()


def test_pad_to_square_and_resize_nearest():
    img = np.ones((6, 2, 3), np.uint8)
    p = core.pad_to_square(img, 0)
    assert p.shape == (6, 6, 3) and p[:, 2:4].all() and not p[:, :2].any() and not p[:, 4:].any()
    assert core.pad_to_square(np.ones((4, 4, 3), np.uint8)).shape == (4, 4, 3)
    r = core.resize_nearest(np.arange(4).reshape(2, 2), 4, 4)
    assert r.shape == (4, 4) and (r[:2, :2] == 0).all() and (r[2:, 2:] == 3).all()


# ----------------------------------------------------------------- queue and batching


def test_pending_queue_drops_oldest_and_counts():
    q = core.PendingQueue(max_pending=3)
    assert q.push(1) == [] and q.push(2) == [] and q.push(3) == []
    assert q.push(4) == [1]
    assert q.push(5) == [2]
    assert q.items() == [3, 4, 5] and q.dropped == 2 and len(q) == 3
    q.remove(4)
    assert q.items() == [3, 5]
    with pytest.raises(ValueError):
        core.PendingQueue(0)


def test_make_batches_grouping():
    assert core.make_batches([], 8) == []
    assert core.make_batches([3, 0, 4], 8) == [[0, 2]]                 # empty request skipped
    assert core.make_batches([3, 4, 2], 8) == [[0, 1], [2]]            # 3+4+2 > 8
    assert core.make_batches([8, 1], 8) == [[0], [1]]                  # exact fill flushes
    assert core.make_batches([12, 2], 8) == [[0], [1]]                 # oversize alone, not split
    assert core.make_batches([1] * 10, 8) == [list(range(8)), [8, 9]]
    for counts in ([5, 5, 5], [1, 7, 1, 7], [2, 2, 2, 2, 2]):
        b = core.make_batches(counts, 8)
        flat = [i for g in b for i in g]
        assert flat == list(range(len(counts)))                         # order preserved, none lost
        assert all(sum(counts[i] for i in g) <= 8 for g in b)


# ------------------------------------------------------------------------- embeddings


def test_l2_normalize():
    x = np.array([[3.0, 4.0], [0.0, 0.0], [np.nan, 1.0], [1e-3, 0.0]], np.float32)
    y, ok = core.l2_normalize(x)
    assert ok.tolist() == [True, False, False, True]
    assert y[0].tolist() == pytest.approx([0.6, 0.8])
    assert (y[1] == 0).all() and (y[2] == 0).all()
    assert y[3].tolist() == pytest.approx([1.0, 0.0])
    assert y.dtype == np.float32


def test_l2_normalize_random_unit_norm_and_fp16_input():
    rng = np.random.RandomState(0)
    x = rng.randn(8, 512).astype(np.float16) * 30
    y, ok = core.l2_normalize(x)
    assert ok.all() and y.dtype == np.float32
    assert np.linalg.norm(y, axis=1) == pytest.approx(np.ones(8), abs=1e-6)
    y1, ok1 = core.l2_normalize(x[0])                                  # 1-D input
    assert y1.shape == (1, 512) and ok1.all()


def test_assemble_result_order_and_invalid():
    emb = np.array([[1, 0, 0], [0, 1, 0]], np.float32)
    ok = np.array([True, False])
    valid, embs = core.assemble_result(4, [1, 0, -1, 1], emb, ok, 3)
    assert valid == [False, True, False, False]
    assert embs[1].tolist() == [1, 0, 0]
    for i in (0, 2, 3):
        assert embs[i].tolist() == [0, 0, 0] and embs[i].dtype == np.float32
