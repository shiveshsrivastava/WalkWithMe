"""Model definitions and inference wrappers for the three networks of WalkWithMe.

    SignalDetector   YOLO26n (Ultralytics), finds pedestrian-signal boxes in a 960x544 letterbox
    StateClassifier  MobileNetV3-Small, reads the signal state from a crop of the full-resolution frame
    Segmenter        LR-ASPP on MobileNetV3-Small, labels other / sidewalk / crosswalk at 288x512

build_state_classifier() and build_segmentation_model() are the architectures used for training
(src/training/train_state_cls.py, src/training/train_seg.py) and for loading the checkpoints.
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision
from torchvision.models import MobileNet_V3_Large_Weights, MobileNet_V3_Small_Weights
from torchvision.models._utils import IntermediateLayerGetter
from torchvision.models.segmentation.lraspp import LRASPP

os.environ.setdefault("YOLO_AUTOINSTALL", "False")  # never let Ultralytics pip-install packages

import config
from utils import crop_for_classifier, normalize


# ---------------------------------------------------------------------------------------- definitions
def build_state_classifier(num_classes: int = len(config.STATES), pretrained: bool = True) -> nn.Module:
    """MobileNetV3-Small with a new last layer; ImageNet initialisation for training."""
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    m = torchvision.models.mobilenet_v3_small(weights=weights)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_classes)
    return m


def build_segmentation_model(num_classes: int, pretrained: bool = True, dilated: bool = True,
                             backbone_name: str = "small") -> nn.Module:
    """LR-ASPP head on a MobileNetV3 backbone (low-level branch at stride 8, high-level at the last stage)."""
    if backbone_name == "large":
        weights = MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = torchvision.models.mobilenet_v3_large(weights=weights, dilated=dilated).features
    else:
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = torchvision.models.mobilenet_v3_small(weights=weights, dilated=dilated).features
    # Same stage choice as torchvision's lraspp_mobilenet_v3_large: low = stride 8, high = last.
    stages = [0] + [i for i, b in enumerate(backbone) if getattr(b, "_is_cn", False)] + [len(backbone) - 1]
    low, high = stages[-4], stages[-1]
    body = IntermediateLayerGetter(backbone, return_layers={str(low): "low", str(high): "high"})
    return LRASPP(body, backbone[low].out_channels, backbone[high].out_channels, num_classes)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------------------- inference
class SignalDetector:
    """Class-agnostic signal proposals: the detector's own state output is ignored."""

    def __init__(self, weights: Path, imgsz: int = config.DETECTOR_IMGSZ) -> None:
        from ultralytics import YOLO
        self.model = YOLO(str(weights), task="detect")
        self.imgsz = imgsz

    def __call__(self, bgr: np.ndarray, conf: float = config.DETECTOR_CONF,
                 max_det: int = config.MAX_PROPOSALS) -> list[tuple[list[float], float]]:
        """Return up to max_det (box xyxy in frame pixels, detector score), best first."""
        # nms=False: YOLO26's NMS-free one-to-one head, the head the phone runs
        r = self.model.predict(bgr, imgsz=self.imgsz, conf=conf, iou=config.DETECTOR_IOU, nms=False,
                               verbose=False)[0]
        boxes = r.boxes.xyxy.cpu().numpy()
        scores = r.boxes.conf.cpu().numpy()
        order = np.argsort(-scores)[:max_det]
        return [(boxes[i].tolist(), float(scores[i])) for i in order]


class StateClassifier:
    """Signal state from full-resolution crops; returns one probability row per box."""

    def __init__(self, weights: Path) -> None:
        ck = torch.load(weights, map_location="cpu", weights_only=False)
        self.classes = tuple(ck["classes"])
        self.px, self.ctx = ck["px"], ck["ctx"]
        self.dev = _device()
        self.model = build_state_classifier(len(self.classes), pretrained=False)
        self.model.load_state_dict(ck["model"])
        self.model.eval().to(self.dev)

    @torch.no_grad()
    def __call__(self, bgr: np.ndarray, boxes: list[list[float]]) -> np.ndarray:
        if not boxes:
            return np.zeros((0, len(self.classes)), np.float32)
        x = torch.stack([normalize(crop_for_classifier(bgr, b, self.ctx, self.px)) for b in boxes])
        return torch.softmax(self.model(x.to(self.dev)), 1).cpu().numpy()


class Segmenter:
    """Per-pixel other / sidewalk / crosswalk on a 288x512 portrait resize of the frame."""

    def __init__(self, weights: Path) -> None:
        ck = torch.load(weights, map_location="cpu", weights_only=False)
        self.classes = tuple(ck["classes"])
        self.w, self.h = ck["w"], ck["h"]
        self.dev = _device()
        self.model = build_segmentation_model(len(self.classes), pretrained=False, dilated=ck.get("dilated", True),
                                              backbone_name=ck.get("backbone", "small"))
        self.model.load_state_dict(ck["model"])
        self.model.eval().to(self.dev)

    @torch.no_grad()
    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        """Class map (h x w = 512 x 288, uint8) for a portrait BGR frame."""
        small = cv2.resize(bgr, (self.w, self.h), interpolation=cv2.INTER_AREA)
        x = normalize(small)[None].to(self.dev)
        return self.model(x)["out"].argmax(1)[0].byte().cpu().numpy()
