"""ROS-free, torch-free helpers of the appearance worker (numpy only, Python >= 3.6).

Everything that can be tested without ROS/CLIP lives here:
  * StampRingBuffer      exact-stamp lookup, eviction by age/size, time-jump reset
  * clamp_box / crop     box clamping at image borders
  * depth_foreground_mask, mask_background   depth-range foreground masking
  * prepare_crop         full per-detection crop pipeline with validity flag
  * PendingQueue         max_pending drop-oldest policy (+ drop counter)
  * resolve_request      ready / wait / missing decision for one request
  * make_batches         group crops of several requests into batches of <= max_batch
  * l2_normalize         row-wise L2 normalisation, zero/non-finite rows flagged invalid

Stamps are handled as integer nanoseconds (see stamp_to_ns) so that "exact header.stamp"
lookup has no floating-point issues.
"""

from collections import OrderedDict, deque

import numpy as np

# ----------------------------------------------------------------------------- stamps


def stamp_to_ns(secs, nsecs):
    """(secs, nsecs) of a ros header stamp -> integer nanoseconds."""
    return int(secs) * 1000000000 + int(nsecs)


# ----------------------------------------------------------------------- ring buffer

# lookup status codes
HIT = "hit"            # stamp is in the buffer
FUTURE = "future"      # stamp is newer than everything received so far (may still arrive)
EVICTED = "evicted"    # stamp is older than the oldest kept item (gone)
MISSING = "missing"    # stamp lies inside the covered range but was never received
EMPTY = "empty"        # buffer has no item at all (treated like FUTURE by resolve_request)


class StampRingBuffer(object):
    """Items keyed by exact integer stamp [ns].

    Kept for at most `max_age_ns` behind the newest stamp and at most `max_items` items.
    If a stamp arrives that is more than `reset_jump_ns` older than the newest one (sim/bag
    time restarted), the buffer is cleared and restarted from that stamp.
    """

    def __init__(self, max_age_s=1.0, max_items=60, reset_jump_s=None):
        if max_items < 1:
            raise ValueError("max_items must be >= 1")
        self.max_age_ns = int(round(max_age_s * 1e9))
        self.max_items = int(max_items)
        if reset_jump_s is None:
            reset_jump_s = max(2.0 * max_age_s, 1.0)
        self.reset_jump_ns = int(round(reset_jump_s * 1e9))
        self._items = OrderedDict()   # stamp_ns -> item, insertion order
        self.resets = 0

    def __len__(self):
        return len(self._items)

    def __contains__(self, key):
        return key in self._items

    def newest(self):
        return max(self._items) if self._items else None

    def oldest(self):
        return min(self._items) if self._items else None

    def put(self, key, item):
        """Insert (or replace) the item for `key` and evict. Returns the number evicted."""
        key = int(key)
        newest = self.newest()
        if newest is not None and key < newest - self.reset_jump_ns:
            self._items.clear()
            self.resets += 1
        self._items[key] = item
        return self._evict()

    def _evict(self):
        n = 0
        newest = max(self._items)
        # age: drop everything older than newest - max_age
        for k in [k for k in self._items if k < newest - self.max_age_ns]:
            del self._items[k]
            n += 1
        # size: drop smallest stamps first
        while len(self._items) > self.max_items:
            del self._items[min(self._items)]
            n += 1
        return n

    def get(self, key):
        """Exact-stamp lookup. Returns item or None."""
        return self._items.get(int(key))

    def lookup(self, key):
        """Returns (item_or_None, status)."""
        key = int(key)
        if not self._items:
            return None, EMPTY
        if key in self._items:
            return self._items[key], HIT
        if key > max(self._items):
            return None, FUTURE
        if key < min(self._items):
            return None, EVICTED
        return None, MISSING


def resolve_request(stamp_ns, rgb_ring, depth_ring, need_depth, waited_s, wait_s):
    """Decide what to do with a request whose image stamp is `stamp_ns`.

    Returns one of
      "ready"       rgb (and depth if need_depth) present
      "wait"        the missing image may still arrive (stamp newer than the buffer) and
                    waited_s < wait_s
      "no_rgb"      rgb image for this exact stamp is not available (give up)
      "no_depth"    rgb is there but the depth image of this stamp is not (give up)
    """
    _, s_rgb = rgb_ring.lookup(stamp_ns)
    if s_rgb != HIT:
        if s_rgb in (FUTURE, EMPTY) and waited_s < wait_s:
            return "wait"
        return "no_rgb"
    if need_depth:
        _, s_d = depth_ring.lookup(stamp_ns)
        if s_d != HIT:
            if s_d in (FUTURE, EMPTY) and waited_s < wait_s:
                return "wait"
            return "no_depth"
    return "ready"


# ------------------------------------------------------------------------ crop + mask


def clamp_box(x, y, w, h, img_w, img_h):
    """Clamp the box (top-left x, y, size w, h) to the image. Returns (x0, y0, x1, y1)
    with x1, y1 exclusive, or None if the clamped box is empty."""
    x0 = max(int(x), 0)
    y0 = max(int(y), 0)
    x1 = min(int(x) + int(w), int(img_w))
    y1 = min(int(y) + int(h), int(img_h))
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def scale_box(box, sx, sy):
    """Scale an (x0, y0, x1, y1) box to another image resolution (depth vs rgb)."""
    x0, y0, x1, y1 = box
    return (int(np.floor(x0 * sx)), int(np.floor(y0 * sy)),
            int(np.ceil(x1 * sx)), int(np.ceil(y1 * sy)))


def depth_to_meters(depth, int_scale=0.001):
    """Depth image -> float32 metres. Integer images (16UC1, mm) are multiplied by int_scale,
    float images (32FC1) are taken as metres. Non-finite and <=0 become NaN."""
    d = np.asarray(depth)
    if np.issubdtype(d.dtype, np.integer):
        d = d.astype(np.float32) * np.float32(int_scale)
    else:
        d = d.astype(np.float32, copy=True)
    d[~np.isfinite(d)] = np.nan
    d[d <= 0.0] = np.nan
    return d


def depth_range_valid(dmin, dmax):
    """True if (dmin, dmax) is a usable foreground range."""
    return bool(np.isfinite(dmin) and np.isfinite(dmax) and dmax > dmin and dmax > 0.0)


def depth_foreground_mask(depth_m_crop, dmin, dmax):
    """Boolean mask of pixels with dmin <= depth <= dmax (NaN depth is background)."""
    with np.errstate(invalid="ignore"):
        return (depth_m_crop >= dmin) & (depth_m_crop <= dmax)


def mask_background(rgb_crop, mask, fill=0):
    """Copy of rgb_crop with pixels where mask is False set to `fill` (v1: 0 = black)."""
    out = rgb_crop.copy()
    out[~mask] = fill
    return out


def resize_nearest(img, out_h, out_w):
    """Nearest-neighbour resize with numpy only (used to bring a depth-resolution mask to
    rgb resolution)."""
    h, w = img.shape[:2]
    ys = np.minimum((np.arange(out_h) * h / float(out_h)).astype(int), h - 1)
    xs = np.minimum((np.arange(out_w) * w / float(out_w)).astype(int), w - 1)
    return img[ys][:, xs]


def pad_to_square(img, fill=0):
    """Centre-pad an HxWxC image to a square (side = max(H, W)) with `fill`."""
    h, w = img.shape[:2]
    s = max(h, w)
    out = np.full((s, s) + img.shape[2:], fill, dtype=img.dtype)
    y0 = (s - h) // 2
    x0 = (s - w) // 2
    out[y0:y0 + h, x0:x0 + w] = img
    return out


# invalid reasons (for counters)
OK = "ok"
BAD_BOX = "bad_box"            # box empty/outside the image after clamping
TOO_SMALL = "too_small"        # clamped box smaller than min_w/min_h
NO_FOREGROUND = "no_foreground"  # fewer than min_fg_frac pixels inside the depth range
NO_IMAGE = "no_image"          # rgb image of that stamp unavailable
NO_DEPTH = "no_depth"          # depth image of that stamp unavailable (need_depth)
ENCODE_FAIL = "encode_fail"    # embedding non-finite / zero


def prepare_crop(rgb, box_xywh, dmin=float("nan"), dmax=float("nan"), depth_m=None,
                 min_w=10, min_h=10, min_fg_frac=0.10, fill=0):
    """Crop one detection from `rgb` (HxWx3, same-stamp image).

    box_xywh = (x, y, w, h) in rgb pixels. depth_m: float32 metres image (NaN = no depth) of
    the same stamp, possibly of different resolution than rgb (boxes are rescaled), or None
    (no masking). If (dmin, dmax) is not a valid range, the crop is not masked.

    Returns (crop_or_None, reason). reason == OK iff crop is not None.
    """
    img_h, img_w = rgb.shape[:2]
    cb = clamp_box(box_xywh[0], box_xywh[1], box_xywh[2], box_xywh[3], img_w, img_h)
    if cb is None:
        return None, BAD_BOX
    x0, y0, x1, y1 = cb
    if (x1 - x0) < min_w or (y1 - y0) < min_h:
        return None, TOO_SMALL
    crop = rgb[y0:y1, x0:x1]

    if depth_m is not None and depth_range_valid(dmin, dmax):
        dh, dw = depth_m.shape[:2]
        if (dh, dw) == (img_h, img_w):
            dcrop = depth_m[y0:y1, x0:x1]
        else:
            db = scale_box(cb, dw / float(img_w), dh / float(img_h))
            dx0, dy0 = max(db[0], 0), max(db[1], 0)
            dx1, dy1 = min(db[2], dw), min(db[3], dh)
            if dx1 <= dx0 or dy1 <= dy0:
                return None, BAD_BOX
            dcrop = resize_nearest(depth_m[dy0:dy1, dx0:dx1], y1 - y0, x1 - x0)
        m = depth_foreground_mask(dcrop, dmin, dmax)
        if float(m.mean()) < min_fg_frac:
            return None, NO_FOREGROUND
        crop = mask_background(crop, m, fill)
    else:
        crop = crop.copy()
    return crop, OK


# ------------------------------------------------------------------- queue and batching


class PendingQueue(object):
    """FIFO of pending requests, keeping only the latest `max_pending` (drop oldest).

    Not thread-safe by itself; the worker holds its own lock around calls.
    """

    def __init__(self, max_pending=4):
        if max_pending < 1:
            raise ValueError("max_pending must be >= 1")
        self.max_pending = int(max_pending)
        self._q = deque()
        self.dropped = 0

    def __len__(self):
        return len(self._q)

    def push(self, item):
        """Append item; returns the list of dropped (oldest) items."""
        self._q.append(item)
        dropped = []
        while len(self._q) > self.max_pending:
            dropped.append(self._q.popleft())
        self.dropped += len(dropped)
        return dropped

    def items(self):
        return list(self._q)

    def remove(self, item):
        self._q.remove(item)

    def clear(self):
        self._q.clear()


def make_batches(counts, max_batch=8):
    """Group requests into batches of at most `max_batch` crops, preserving order.

    counts[i] = number of valid crops of request i. Requests are never split across batches
    (their result is one message); a request with more than max_batch crops forms its own
    (oversize) batch. Requests with 0 crops are not part of any batch.
    Returns a list of lists of request indices.
    """
    batches, cur, cur_n = [], [], 0
    for i, c in enumerate(counts):
        if c <= 0:
            continue
        if cur and cur_n + c > max_batch:
            batches.append(cur)
            cur, cur_n = [], 0
        cur.append(i)
        cur_n += c
        if cur_n >= max_batch:
            batches.append(cur)
            cur, cur_n = [], 0
    if cur:
        batches.append(cur)
    return batches


# ---------------------------------------------------------------------- embeddings


def l2_normalize(x, eps=1e-8):
    """Row-wise L2 normalisation in float32 (computed in float32 even for fp16 input).

    Returns (normalised [N, D] float32, ok [N] bool). Rows with non-finite entries or norm
    < eps are returned as zeros with ok=False.
    """
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    finite = np.isfinite(x).all(axis=1)
    xs = np.where(finite[:, None], x, 0.0).astype(np.float32)
    n = np.sqrt((xs.astype(np.float64) ** 2).sum(axis=1)).astype(np.float32)
    ok = finite & (n >= eps)
    out = np.zeros_like(xs)
    out[ok] = xs[ok] / n[ok][:, None]
    return out, ok


def assemble_result(n_det, crop_index, emb, emb_ok, dim):
    """Build per-detection (valid, embeddings) lists for one request.

    crop_index[i] = row of `emb` for detection i, or -1 if no crop was encoded.
    Invalid detections get a zero vector of length `dim` (never short/empty, so a consumer
    indexing blindly cannot fail) and valid=False.
    Returns (valid list[bool], embeddings list[np.ndarray float32 [dim]]).
    """
    valid, embs = [], []
    for i in range(n_det):
        r = crop_index[i]
        if r >= 0 and bool(emb_ok[r]):
            valid.append(True)
            embs.append(emb[r].astype(np.float32))
        else:
            valid.append(False)
            embs.append(np.zeros(dim, dtype=np.float32))
    return valid, embs
