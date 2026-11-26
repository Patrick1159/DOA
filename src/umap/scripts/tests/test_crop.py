"""Unit test of the clip node crop (crop_mode bbox | maskfill_letterbox). Runs without ROS (rospy stubbed) and without torch (tensor-level
checks are skipped with a message when torch/torchvision are missing).
  python3 -m unittest src/umap/scripts/tests/test_crop.py      (or pytest)"""
import os, sys, types, unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if "rospy" not in sys.modules:   # utils.py only uses rospy.log*
    stub = types.ModuleType("rospy")
    for n in ("logdebug", "logerr", "loginfo", "logwarn"):
        setattr(stub, n, lambda *a, **k: None)
    sys.modules["rospy"] = stub

import crop_ops
from utils import ImageProcessor


def synthetic(h=480, w=640, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (h, w, 3), dtype=np.uint8)


def tall_mask(h=480, w=640, y0=100, x0=300, mh=90, mw=30):
    m = np.zeros((h, w), np.uint8)
    m[y0:y0 + mh, x0:x0 + mw] = 255
    return m


class CropTest(unittest.TestCase):
    def setUp(self):
        self.img = synthetic()
        self.ip = ImageProcessor(types.SimpleNamespace(MIN_ROI_HEIGHT=10, MIN_ROI_WIDTH=10))

    def test_bbox_identical_to_old_path(self):
        m = tall_mask(); m[120:130, 305:310] = 0       # a hole inside: bbox mode must NOT mask it
        old = self.ip.extract_roi_from_mask(self.img, m, False)        # the call the node made before (FOREGROUND_ONLY False)
        new = self.ip.extract_crop(self.img, m, "bbox")
        self.assertTrue(np.array_equal(old, new)); self.assertEqual(old.dtype, new.dtype); self.assertEqual(new.shape, (90, 30, 3))
        self.assertTrue(np.array_equal(crop_ops.make_crop(self.img, m, "bbox"), old))
        self.assertTrue(np.array_equal(crop_ops.bbox_roi(self.img, m), old))

    def test_bbox_tensor_identical(self):
        try:
            import torch, torchvision.transforms as T, PIL.Image, cv2
        except ImportError as e:
            self.skipTest("torch/torchvision missing (%s): tensor-level check skipped" % e)
        tf = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224), T.ToTensor(),
                        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
        m = tall_mask()
        a = tf(PIL.Image.fromarray(cv2.cvtColor(self.ip.extract_roi_from_mask(self.img, m, False), cv2.COLOR_BGR2RGB)))
        b = tf(PIL.Image.fromarray(cv2.cvtColor(self.ip.extract_crop(self.img, m, "bbox"), cv2.COLOR_BGR2RGB)))
        self.assertTrue(torch.equal(a, b))

    def test_letterbox_tall_mask_keeps_full_extent(self):
        m = tall_mask(mh=90, mw=30)
        out = crop_ops.maskfill_letterbox(self.img, m)
        self.assertEqual(out.shape, (224, 224, 3)); self.assertEqual(out.dtype, np.uint8)
        fill = np.array(crop_ops.FILL_BGR, np.uint8)
        content = np.any(out != fill, axis=2)
        rows, cols = np.where(content)
        self.assertEqual((rows.min(), rows.max()), (0, 223))                 # full height used: 224-high region
        w = cols.max() - cols.min() + 1
        self.assertAlmostEqual(w, 224 * 30 / 90, delta=2)                    # aspect 30:90 kept (~75 px wide)
        self.assertLess(abs((cols.min() + cols.max()) / 2 - 111.5), 2)       # centred

    def test_letterbox_background_normalises_to_zero(self):
        m = tall_mask(); m[110:120, 305:315] = 0
        out = crop_ops.maskfill_letterbox(self.img, m)
        rgb = out[..., ::-1].astype(np.float32) / 255.0
        norm = (rgb - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
        self.assertTrue(np.array_equal(out[0, 0], crop_ops.FILL_BGR))        # padding corner
        self.assertLess(np.abs(norm[0, 0]).max(), 0.02)                      # ~0 after normalisation (uint8 rounding of the mean)
        # background hole inside the mask bbox is filled too: map hole centre (115, 310) into the letterbox
        s = 224 / 90.0; y = int((115 - 100) * s); x = int((310 - 300) * s + (224 - 30 * s) / 2)
        self.assertLess(np.abs(norm[y, x]).max(), 0.02)

    def test_letterbox_wide_mask_and_empty(self):
        m = tall_mask(mh=30, mw=90)
        out = crop_ops.maskfill_letterbox(self.img, m)
        cols = np.where(np.any(out != np.array(crop_ops.FILL_BGR, np.uint8), axis=2))[1]
        self.assertEqual((cols.min(), cols.max()), (0, 223))
        empty = crop_ops.maskfill_letterbox(self.img, np.zeros((480, 640), np.uint8))
        self.assertTrue((empty == np.array(crop_ops.FILL_BGR, np.uint8)).all())
        with self.assertRaises(ValueError):
            crop_ops.make_crop(self.img, m, "nope")


if __name__ == "__main__":
    unittest.main(verbosity=2)
