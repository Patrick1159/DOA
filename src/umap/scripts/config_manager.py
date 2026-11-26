import torch
import rospy

class ExtractorConfig:
    """Configuration constants for the feature extractor"""

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    # Model paths
    FASTSAM_LIB_PATH = "/home/patrick/FastSAM/"
    FASTSAM_WEIGHTS_PATH = '/home/patrick/FastSAM/weights/FastSAM-s.pt'
    CLIP_MODEL_NAME = "ViT-B/32"

    # Appearance backbone: clip_vitb32 (v1 default) | dinov2_vits14 | dinov3_vits16 | resnet50
    APPEARANCE_BACKBONES = ("clip_vitb32", "dinov2_vits14", "dinov3_vits16", "resnet50")
    APPEARANCE_BACKBONE = "clip_vitb32"
    # Paths as in the scot:noetic container (host ~/SCOT/venvs/appfeat mounted at /venvs)
    DINOV2_REPO = "/venvs/dinov2"
    DINOV2_WEIGHTS = "/venvs/models/dinov2_vits14_pretrain.pth"
    # DINOv3 ViT-S/16, HF transformers format (config.json, preprocessor_config.json, model.safetensors); needs transformers >= 4.56
    # (host /data/dinov3_vits16 mounted at /models/dinov3_vits16; local files only, no hub access)
    DINOV3_DIR = "/models/dinov3_vits16"
    # torchvision IMAGENET1K_V1 state dict; if the file is missing, torchvision's own cache/download is used
    RESNET50_WEIGHTS = "/venvs/torchhub/hub/checkpoints/resnet50-0676ba61.pth"
    # Optional feature dump (private params ~dump_backbones / ~dump_dir of para_clipnode.py). Empty = off, behaviour unchanged.
    DUMP_BACKBONES = ()
    DUMP_DIR = ""
    # Crop fed to the DINO / ResNet backbone (private param ~crop_mode of para_clipnode.py, see crop_ops.py): bbox (shipped, default) | maskfill_letterbox
    CROP_MODE = "bbox"
    
    # Processing parameters
    FOREGROUND_ONLY = False
    BOOST_CLIP = True
    RUN_SAM = True
    RUN_CLIP = True
    ENABLE_MASK_DEBUG = True  # Enable mask debug visualization
    PARALLEL = True
    
    # SAM parameters
    SAM_CONFIDENCE = 0.35
    SAM_IOU = 0.8
    SAM_IMAGE_SIZE = 64
    SAM_BATCH_SIZE = 12  # Batch inference - adjust based on GPU memory (2-8 recommended)
    SAM_ENABLE_BATCH = True  # Enable batch processing for FastSAM
    
    # ROI parameters
    MAX_ROI_SIZE = 200
    MIN_ROI_WIDTH = 10
    MIN_ROI_HEIGHT = 10
    
    # Visualization parameters
    FONT_SCALE = 0.7
    FONT_THICKNESS = 2
    MAX_COLORS = 100