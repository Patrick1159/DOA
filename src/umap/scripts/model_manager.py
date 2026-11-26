import rospy
import torch
import clip
import cv2
import PIL
import sys
import time
from config_manager import ExtractorConfig
import numpy as np

# PyTorch 2.6+ defaults to weights_only=True, which rejects third-party
# checkpoint classes (e.g. ultralytics.nn.tasks.SegmentationModel).
# Revert to the pre-2.6 behaviour for trusted local model files.
_orig_torch_load = torch.load
def _patched_load(*args, **kwargs):
    kwargs.setdefault('weights_only', False)
    return _orig_torch_load(*args, **kwargs)
torch.load = _patched_load

sys.path.append(ExtractorConfig.FASTSAM_LIB_PATH)
from fastsam import FastSAM, FastSAMPrompt

class ModelManager:
    """Manages AI models for feature extraction"""
    
    def __init__(self, config):
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize CLIP and FastSAM models on demand.

        Only models that are actually needed (per RUN_SAM / RUN_CLIP) are
        loaded onto the GPU.  Loading both unconditionally wastes ~1 GB of
        VRAM per Python process (2 nodes × 2 models ≈ 2 GB total), which can
        cause GPU memory pressure and cascade into upstream pipeline failures.
        """
        try:
            rospy.loginfo(f"Initializing models on device: {self.device}"
                          f"  (run_sam={self.config.RUN_SAM}, run_clip={self.config.RUN_CLIP})")

            self.fastsam_model = None
            self.clip_model = None
            self.clip_preprocess = None
            self.backbone = self.config.APPEARANCE_BACKBONE
            self.backbone_model = None   # dinov2_vits14 / resnet50 (CLIP uses clip_model)
            self.backbone_tf = None
            self.feature_dim = None

            if self.config.RUN_SAM:
                rospy.loginfo("Loading FastSAM model...")
                self.fastsam_model = FastSAM(self.config.FASTSAM_WEIGHTS_PATH)
                rospy.loginfo("FastSAM model loaded.")

            if self.config.RUN_CLIP:
                if self.backbone == "clip_vitb32":
                    rospy.loginfo("Loading CLIP model...")
                    self.clip_model, self.clip_preprocess = clip.load(
                        self.config.CLIP_MODEL_NAME, device=self.device)
                    rospy.loginfo("CLIP model loaded.")
                    self.feature_dim = 512
                else:
                    self._load_backbone(self.backbone)
                rospy.loginfo(f"Appearance backbone: {self.backbone}, "
                              f"feature dim: {self.feature_dim}, device: {self.device}")

            rospy.loginfo("Models initialized successfully")

        except Exception as e:
            rospy.logerr(f"Failed to initialize models: {e}")
            raise
    
    def _load_backbone(self, name):
        """Load the non-CLIP appearance backbone (frozen, eval, fp32) and its preprocessing.
        dinov3_vits16: see its branch (HF format, own preprocessing).

        Same extractors as tools/appearance_feat/extract_all.py: DINOv2 ViT-S/14 CLS token
        and torchvision ResNet-50 IMAGENET1K_V1 global-average-pool, both with the
        std_tf() preprocessing (Resize 256 bicubic, CenterCrop 224, ImageNet normalise).
        """
        import os
        import torchvision
        import torchvision.transforms as T
        rospy.loginfo(f"Loading appearance backbone {name}...")
        if name == "dinov2_vits14":
            model = torch.hub.load(self.config.DINOV2_REPO, "dinov2_vits14",
                                   source="local", pretrained=False)
            model.load_state_dict(torch.load(self.config.DINOV2_WEIGHTS, map_location="cpu"))
            self.feature_dim = 384
        elif name == "dinov3_vits16":
            # HF DINOv3ViTModel (needs transformers >= 4.56). Feature = pooler_output (= final-layernormed CLS token),
            # preprocessing from preprocessor_config.json: direct resize to 224x224 (bilinear), ImageNet mean/std.
            import json
            from transformers import DINOv3ViTModel
            ddir = self.config.DINOV3_DIR
            pp = json.load(open(os.path.join(ddir, "preprocessor_config.json")))
            hw = (pp["size"]["height"], pp["size"]["width"])
            hf = DINOv3ViTModel.from_pretrained(ddir, local_files_only=True, torch_dtype=torch.float32)

            class _Dinov3Pool(torch.nn.Module):
                def __init__(self, m):
                    super().__init__()
                    self.m = m
                def forward(self, x):
                    o = self.m(pixel_values=x)
                    return o.pooler_output if getattr(o, "pooler_output", None) is not None else o.last_hidden_state[:, 0]
            model = _Dinov3Pool(hf)
            self.feature_dim = hf.config.hidden_size
            self.backbone_model = model.to(self.device).eval()
            self.backbone_tf = T.Compose([
                T.Resize(hw, interpolation=T.InterpolationMode.BILINEAR),
                T.ToTensor(), T.Normalize(mean=pp["image_mean"], std=pp["image_std"])])
            rospy.loginfo(f"Backbone {name} loaded (transformers {__import__('transformers').__version__}).")
            return
        elif name == "resnet50":
            wpath = self.config.RESNET50_WEIGHTS
            if wpath and os.path.isfile(wpath):
                model = torchvision.models.resnet50(weights=None)
                model.load_state_dict(torch.load(wpath, map_location="cpu"))
            else:
                rospy.logwarn(f"resnet50 weights file '{wpath}' not found, using torchvision cache/download")
                model = torchvision.models.resnet50(
                    weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
            model.fc = torch.nn.Identity()
            self.feature_dim = 2048
        else:
            raise ValueError(f"unknown appearance backbone '{name}'")
        self.backbone_model = model.to(self.device).eval()
        self.backbone_tf = T.Compose([
            T.Resize(256, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224),
            T.ToTensor(), T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
        # crop_mode maskfill_letterbox: the crop is already 224 x 224 (crop_ops.py), only tensor conversion and normalisation
        self.letterbox_tf = T.Compose([T.ToTensor(), T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
        rospy.loginfo(f"Backbone {name} loaded.")

    def init_dump_backbones(self, names):
        """Optional (~dump_backbones): load every listed backbone once, frozen eval fp32, next to the configured one.
        The configured backbone is reused (not loaded twice). Each extra extractor is a ModelManager shell whose
        extract_appearance_features_batch runs the same code path as the K5 switch (CLIP: halving boost + clip preprocess;
        others: _load_backbone transform), so the dumped features are what the node would publish with that backbone."""
        self.dump_models = {}
        for n in names:
            if n == self.backbone:
                self.dump_models[n] = self
                continue
            m = object.__new__(ModelManager)
            m.config, m.device, m.backbone = self.config, self.device, n
            m.fastsam_model = m.clip_model = m.clip_preprocess = m.backbone_model = m.backbone_tf = m.feature_dim = None
            if n == "clip_vitb32":
                m.clip_model, m.clip_preprocess = clip.load(self.config.CLIP_MODEL_NAME, device=self.device)
                m.feature_dim = 512
            else:
                m._load_backbone(n)
            self.dump_models[n] = m
            rospy.loginfo(f"[dump] loaded {n} (dim {m.feature_dim})")
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            rospy.loginfo(f"[dump] models loaded: cuda allocated {torch.cuda.memory_allocated()/2**20:.0f} MiB")

    def extract_dump_features(self, images, boost=True):
        """{backbone: (N, D) L2-normalised features or None} for the same crops."""
        return {n: m.extract_appearance_features_batch(images, boost=boost) for n, m in self.dump_models.items()}

    def extract_appearance_features_batch(self, images, boost=True, letterboxed=False):
        """Dispatch on the configured backbone. `boost` (halving) is CLIP-only, as in the pilot. letterboxed=True: the crops are the 224 x 224
        maskfill_letterbox crops of crop_ops.py (DINO / ResNet only; CLIP ignores it)."""
        if self.backbone == "clip_vitb32":
            return self.extract_clip_features_batch(images, boost=boost)
        return self.extract_backbone_features_batch(images, letterboxed=letterboxed)

    def extract_backbone_features_batch(self, images, letterboxed=False):
        """DINOv2 / ResNet-50 features for a list of BGR crops, one forward pass, L2-normalised."""
        if not images:
            return np.empty((0, self.feature_dim), dtype=np.float32)
        try:
            tf = self.backbone_tf
            if letterboxed:
                tf = getattr(self, "letterbox_tf", None)
                if tf is None:   # dinov3 branch: its own preprocessing (direct 224 resize, same mean / std) has no letterbox variant
                    raise RuntimeError("crop_mode maskfill_letterbox is not defined for backbone %s" % self.backbone)
            batch = torch.stack([
                tf(PIL.Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)))
                for im in images]).to(self.device)
            with torch.no_grad():
                f = self.backbone_model(batch).float()
                f = f / f.norm(dim=-1, keepdim=True)
            return f.cpu().numpy()
        except Exception as e:
            rospy.logerr(f"Batch {self.backbone} feature extraction failed: {e}")
            return None

    def extract_clip_features(self, image, boost=True):
        """Extract CLIP features from a single image."""
        try:
            if boost:
                height, width = image.shape[:2]
                resize_shape = (width // 2, height // 2)
                image = cv2.resize(image, resize_shape)

            pil_image = PIL.Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            processed_image = self.clip_preprocess(pil_image).unsqueeze(0).to(self.device)

            with torch.no_grad():
                features = self.clip_model.encode_image(processed_image)
                features /= features.norm(dim=-1, keepdim=True)

            return features.cpu().numpy()

        except Exception as e:
            rospy.logerr(f"CLIP feature extraction failed: {e}")
            return None

    def extract_clip_features_batch(self, images, boost=True):
        """Extract CLIP features from multiple images in one GPU forward pass.

        Args:
            images: List of BGR numpy arrays (may have different sizes).
            boost: If True, halve each image dimension before encoding.

        Returns:
            (N, D) numpy array of L2-normalised features, or None on failure.
        """
        if not images:
            return np.empty((0, 512), dtype=np.float32)

        try:
            processed = []
            for image in images:
                if boost:
                    h, w = image.shape[:2]
                    image = cv2.resize(image, (w // 2, h // 2))
                pil = PIL.Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                processed.append(self.clip_preprocess(pil))

            batch = torch.stack(processed).to(self.device)

            with torch.no_grad():
                features = self.clip_model.encode_image(batch)
                features /= features.norm(dim=-1, keepdim=True)

            return features.cpu().numpy()

        except Exception as e:
            rospy.logerr(f"Batch CLIP feature extraction failed: {e}")
            return None
    
    def run_fastsam(self, image):
        """Run FastSAM segmentation on image"""
        try:
            results = self.fastsam_model(
                image, 
                device=self.device, 
                retina_masks=True,
                conf=self.config.SAM_CONFIDENCE,
                iou=self.config.SAM_IOU,
                imgsz=self.config.SAM_IMAGE_SIZE
            )
            rospy.loginfo("FastSAM processing completed")
            return results
            
        except Exception as e:
            rospy.logerr(f"FastSAM processing failed: {e}")
            return None
    
    def run_fastsam_batch(self, rois, box_ids):
        """Run FastSAM on *all* ROIs in one GPU batch via the standard FastSAM API.

        Passing a list of arrays to fastsam_model() lets its internal dataloader
        stack them into true batched forward passes (controlled by batch_size)."""
        if not self.config.SAM_ENABLE_BATCH or len(rois) <= 1:
            return None

        try:
            target_size = self.config.SAM_IMAGE_SIZE
            resized_rois = [cv2.resize(r, (target_size, target_size)) for r in rois]

            rospy.loginfo(f"Batch FastSAM: {len(rois)} ROIs (imgsz={target_size})")
            t0 = time.time()

            results = self.fastsam_model(
                source=resized_rois,
                device=self.device,
                retina_masks=True,
                conf=self.config.SAM_CONFIDENCE,
                iou=self.config.SAM_IOU,
                imgsz=target_size)

            elapsed = time.time() - t0
            rospy.loginfo(f"Batch FastSAM completed: {len(rois)} ROIs in {elapsed:.3f}s "
                          f"({elapsed / len(rois):.3f}s per ROI)")

            if results is None or len(results) != len(box_ids):
                rospy.logwarn(f"Batch SAM returned {len(results) if results else 0} results "
                              f"for {len(box_ids)} inputs, falling back")
                return None

            batch_results = []
            for box_id, result in zip(box_ids, results):
                batch_results.append((box_id, [result]))
            return batch_results

        except Exception as e:
            rospy.logerr(f"Batch SAM inference failed: {e}, falling back to sequential")
            return None
    
    def run_fastsam_box_prompts(self, image_path, box_prompts, visualize_boxes=False):
        """Run FastSAM with box prompts
        
        Args:
            image_path: Path to the input image
            box_prompts: List of bounding boxes [[x, y, w, h], ...]
            visualize_boxes: If True, draw box prompts on the result image
        """
        try:
            # Run FastSAM on the image
            everything_results = self.fastsam_model(
            image_path,
            device=self.device,
            retina_masks=True,
            imgsz=self.config.SAM_IMAGE_SIZE,
            conf=self.config.SAM_CONFIDENCE,
            iou=self.config.SAM_IOU
            )
            
            # Initialize prompt processor
            prompt_process = FastSAMPrompt(image_path, everything_results, device=self.device)
            
            # Apply box prompts
            annotations = prompt_process.box_prompt(bboxes=box_prompts)
            
            # Visualize box prompts if requested
            if visualize_boxes and hasattr(prompt_process, 'img'):
                result_img = prompt_process.img.copy() if isinstance(prompt_process.img, np.ndarray) else cv2.imread(image_path)
                
                # Draw each box prompt
                for box in box_prompts:
                    x, y, w, h = box
                    cv2.rectangle(result_img, (x, y), (x + w, y + h), (0, 0, 255), 2)  # Red box
                
                prompt_process.img = result_img
            
            rospy.loginfo("FastSAM box prompt processing completed")
            return annotations, prompt_process
            
        except Exception as e:
            rospy.logerr(f"FastSAM box prompt processing failed: {e}")
            return None, None

if __name__ == "__main__":
    import matplotlib
    matplotlib.use('Agg')  # Use non-GUI backend
    
    models = ModelManager(ExtractorConfig)
    # Example usage (replace with actual image data)
    image_path = 'src/umap/scripts/test_img/dogs.jpg'
    dummy_image = cv2.imread(image_path)
    clip_features = models.extract_clip_features(dummy_image)
    
    # Run FastSAM with box prompts
    box_prompts = [[420, 250, 180, 200]]
    annotations, prompt_process = models.run_fastsam_box_prompts(image_path, box_prompts=box_prompts, visualize_boxes=True)
    
    # Visualize segmentation results
    if annotations is not None and prompt_process is not None:
        try:
            prompt_process.plot(
                annotations=annotations,
                output_path='src/umap/scripts/test_img/fastsam_result.jpg',
                withContours=True
            )
            rospy.loginfo("Segmentation visualization saved")
        except Exception as e:
            rospy.logwarn(f"Plot failed with Qt error, trying alternative method: {e}")
            # Alternative: just save the masks directly
            if hasattr(annotations, 'masks') and annotations.masks is not None:
                # Draw masks on original image
                result_img = dummy_image.copy()
                import numpy as np
                for mask in annotations.masks:
                    mask_np = mask.cpu().numpy() if hasattr(mask, 'cpu') else mask
                    colored_mask = np.zeros_like(result_img)
                    colored_mask[mask_np > 0] = [0, 255, 0]  # Green mask
                    result_img = cv2.addWeighted(result_img, 0.7, colored_mask, 0.3, 0)
                cv2.imwrite('src/umap/scripts/test_img/fastsam_result.jpg', result_img)
                rospy.loginfo("Segmentation saved using OpenCV fallback")
    
    print("CLIP Features shape:", clip_features.shape if clip_features is not None else None)
    print("FastSAM annotations:", type(annotations))