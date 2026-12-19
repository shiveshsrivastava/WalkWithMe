"""Hyperparameters, thresholds and paths for WalkWithMe.

Everything that decides the behaviour of the deployed pipeline (src/main.py, demo/demo.py) and the
training setup of the three networks lives here, with the reason for each choice. The training
scripts in src/training/ take their default arguments from this file, so running them without
arguments reproduces the models in the report.

Hardware used for all training: one NVIDIA RTX 4060 Laptop GPU (8 GB), AMD Ryzen 7 7840HS, 14 GB RAM.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ----------------------------------------------------------------------------------------------
# Pre-trained weights (downloaded into checkpoints/ by utils.ensure_weights)
# ----------------------------------------------------------------------------------------------
CHECKPOINTS = ROOT / "checkpoints"
RELEASE_URL = "https://github.com/shiveshsrivastava/WalkWithMe/releases/download/v1.0"
WEIGHTS = {
    # YOLO26n, 1 input image -> boxes; trained on ped_v4 (Ultralytics checkpoint, 5.3 MB)
    "detector": "detector_yolo26n_ped_v4.pt",
    # MobileNetV3-Small, 96x96 crop -> 5 states (6.0 MB)
    "classifier": "state_classifier_mnv3s.pt",
    # LR-ASPP MobileNetV3-Small, 288x512 -> other / sidewalk / crosswalk (4.3 MB)
    "segmentation": "segmentation_lraspp_mnv3s.pt",
}

# ----------------------------------------------------------------------------------------------
# Inference: the configuration evaluated in the report and run by the Android app
# ----------------------------------------------------------------------------------------------
DETECTOR_IMGSZ = 960        # long side; a portrait 4K frame becomes a 960x544 letterbox (no square padding)
DETECTOR_CONF = 0.05        # low on purpose: the detector only proposes, the classifier rejects false boxes
DETECTOR_IOU = 0.6
MAX_PROPOSALS = 4           # top-k boxes per frame passed to the classifier (as in the app)
DETECTOR_EVERY = 2          # video: run the detector on every 2nd frame, reuse its boxes in between

STATES = ("walk", "dont_walk", "countdown", "unlit_or_back", "not_signal")
SPOKEN_STATES = ("walk", "dont_walk", "countdown")   # the last two classes mean "say nothing"
CROP_STORE_CTX = 3.0        # crops are first cut at 3x the box side, 144 px (as stored for training) ...
CROP_STORE_PX = 144
CROP_CTX = 2.0              # ... then the classifier reads the centred 2x window at 96 px
CROP_PX = 96
STATE_FLOORS = {            # minimum classifier probability for a state to count in a frame
    "walk": 0.90,           # lowest value with 0 false "walk" on validation crops (report, Table 4)
    "dont_walk": 0.50,
    "countdown": 0.50,
}
TEMPORAL_CONFIG = ROOT / "configs" / "temporal_two_stage.yaml"   # K-of-M confirmation, holds, cooldown

SEG_EVERY = 3               # video: segmentation sample every 3rd frame (10 Hz at 30 fps)
SEG_REGIONS = {             # fractions of the portrait frame (x0, x1, y0, y1), y from the top
    "ahead": (0.25, 0.75, 0.50, 0.90),   # ground straight ahead, roughly 1-10 m
    "near": (0.25, 0.75, 0.80, 1.00),    # ground at the user's feet
    "far": (0.25, 0.75, 0.35, 0.55),     # ground further ahead, where a street appears while approaching
}
CURB_GATE = {               # speak only while this gate is open
    "theta_ahead": 0.35,    # crosswalk share of "ahead" ...
    "theta_near": 0.50,     # ... or of "near"
    "open_k": 4, "open_m": 5,   # in 4 of the last 5 samples
    "close_sec": 3.0,       # close 3 s after the last such sample
}
DETECT_GATE = {             # run detector + classifier only while approaching / at the curb
    "theta_far": 0.30,
    "theta_ahead": 0.15,
    "open_k": 4, "open_m": 5,
    "hold_sec": 5.0,
}

# ----------------------------------------------------------------------------------------------
# Training (values used for the models in the report)
# ----------------------------------------------------------------------------------------------
TRAIN_DETECTOR = {          # src/training/train.py (Ultralytics); final model = ped_v4
    "weights": "yolo26n.pt",            # COCO-pretrained YOLO26n (Ultralytics downloads it)
    "data": "configs/ped_v4.yaml",      # built by src/tools/build_dataset.py, see README
    "imgsz": 960,
    "epochs": 30,
    "patience": 15,
    "batch": 16,
    "workers": 4,
    "close_mosaic": 5,
    "optimizer": "auto",                # Ultralytics picked AdamW, lr 1.43e-3, momentum 0.9
    "scale_min": 0.03,                  # zoom-out: scale drawn log-uniformly in [0.03, 1] ...
    "log_scale": True,                  # ... so 28% of boxes are < 30 px, like real signals at 15-30 m
    "blur_noise": True,                 # Gaussian blur and sensor noise, p = 0.3 each
    "hsv_h": 0.0,                       # no hue shift: orange (hand) vs white (person) is a real cue
    "hsv_s": 0.7, "hsv_v": 0.4, "fliplr": 0.5, "mosaic": 1.0,
    "seed": 0,
}
TRAIN_CLASSIFIER = {        # src/training/train_state_cls.py; data = crops_v1 (src/tools/build_crops.py)
    "px": 96,
    "epochs": 30,
    "batch": 128,
    "lr": 1e-3,                         # AdamW, weight decay 1e-4, 200 warm-up steps, then cosine
    "weight_decay": 1e-4,
    "warmup_steps": 200,
    "workers": 4,
    "seed": 0,
    # balanced class sampling; re-crop jitter 1.6-2.6x box, centre shift +-15% (imprecise detector
    # boxes); brightness / contrast / saturation jitter; no hue shift; no flips (countdown digits
    # sit on one side of the hand). Best epoch on validation: 23.
}
TRAIN_SEGMENTATION = {      # src/training/train_seg.py --classes v2 --no-dilate (final model)
    "epochs": 40,
    "batch": 16,
    "lr": 1e-3,                         # AdamW, weight decay 1e-4, 500 warm-up steps, then cosine
    "workers": 5,                       # more than ~5 ran the 14 GB machine out of memory
    "input_wh": (288, 512),             # portrait, like the phone held upright
    # class-weighted cross-entropy (1/sqrt(pixel frequency)); full-height portrait crops of the
    # landscape SANPO frames; flips; colour jitter; phone-like HDR tone augmentation (p = 0.5).
}
