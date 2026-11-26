"""Pure (numpy + cv2, no ROS, no torch) crop operations of the clip node.

crop_mode (clip node private param ~crop_mode):
  bbox                the shipped preprocessing input: the mask's bounding box cut out of the image, pixels are not masked (FOREGROUND_ONLY false).
                      The backbone transform (Resize 256 + CenterCrop 224) is applied later by ModelManager and is unchanged.
  maskfill_letterbox  pixels outside the mask are set to the ImageNet mean colour, the mask bbox is letterboxed (aspect kept, padded with the same colour)
                      into a SIZE x SIZE image. ModelManager then applies only ToTensor + Normalize (no Resize / CenterCrop), so the whole mask extent
                      reaches the backbone (CenterCrop of the shipped path cuts the head and feet of a tall person box) and background / padding
                      normalise to ~0.
All images are BGR uint8 as delivered by cv_bridge.
"""
import numpy as np
import cv2

CROP_MODES = ("bbox", "maskfill_letterbox")
LETTERBOX_SIZE = 224
IMAGENET_MEAN_RGB = (0.485, 0.456, 0.406)
# the ImageNet mean as a BGR uint8 colour (123.675, 116.28, 103.53 -> 124, 116, 104 in RGB)
FILL_BGR = tuple(int(round(c * 255.0)) for c in IMAGENET_MEAN_RGB[::-1])


def mask_bbox(mask):
    """(min_y, max_y, min_x, max_x) inclusive of the non-zero pixels, or None when the mask is empty."""
    pts = np.argwhere(mask > 0)
    if len(pts) == 0:
        return None
    (min_y, min_x), (max_y, max_x) = pts.min(axis=0), pts.max(axis=0)
    return int(min_y), int(max_y), int(min_x), int(max_x)


def bbox_roi(image, mask):
    """The shipped ROI (same as ImageProcessor.extract_roi_from_mask(image, mask, remove_background=False))."""
    bb = mask_bbox(mask)
    if bb is None:
        return np.zeros((0, 0, 3), dtype=image.dtype)
    min_y, max_y, min_x, max_x = bb
    return image[min_y:max_y + 1, min_x:max_x + 1]


def maskfill_letterbox(image, mask, size=LETTERBOX_SIZE, fill_bgr=FILL_BGR):
    """Mask bbox, background (mask == 0) set to fill_bgr, resized so that the longer side is `size` (aspect kept), centred on a size x size
    canvas of fill_bgr. Returns a (size, size, 3) uint8 array; an empty mask gives an all-fill canvas."""
    canvas = np.empty((size, size, 3), dtype=image.dtype)
    canvas[:] = fill_bgr
    bb = mask_bbox(mask)
    if bb is None:
        return canvas
    min_y, max_y, min_x, max_x = bb
    roi = image[min_y:max_y + 1, min_x:max_x + 1].copy()
    roi[mask[min_y:max_y + 1, min_x:max_x + 1] == 0] = fill_bgr
    h, w = roi.shape[:2]
    s = size / float(max(h, w))
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_CUBIC
    roi = cv2.resize(roi, (nw, nh), interpolation=interp)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = roi
    return canvas


def make_crop(image, mask, mode):
    if mode == "bbox":
        return bbox_roi(image, mask)
    if mode == "maskfill_letterbox":
        return maskfill_letterbox(image, mask)
    raise ValueError("unknown crop_mode '%s', expected one of %s" % (mode, CROP_MODES))
