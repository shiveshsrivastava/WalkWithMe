"""Train the YOLO26n pedestrian-signal detector (the proposal stage of the pipeline).

Defaults come from config.TRAIN_DETECTOR, so `python src/training/train.py` reproduces the final
detector (ped_v4, runs/train/ped_v4_y26n_960_b16). The dataset YAMLs are built by
src/tools/build_dataset.py (see README).

Augmentation:
  --scale-min / --log-scale  zoom-out only, s drawn log-uniformly in [0.03, 1]. Training signals are
               mostly close-ups while real ones at 15-30 m are 7-20 px; this puts 28% of the
               training boxes under 30 px at 960. Patched into RandomPerspective._compute_affine_matrix.
  --blur-noise mild Gaussian blur (p=0.3, sigma 0.3-1.2 px) and sensor noise (p=0.3, sigma 2-8
               grey levels) on training images: distant signals are soft and noisy, web close-ups
               are sharp. Patched into YOLODataset.build_transforms.
  hsv_h=0      no hue shift: orange (hand) vs white (walking person) is part of the signal.
  fliplr=0.5   a mirrored walking person still means walk. mosaic=1.0 (default) helps small objects.
"""
import argparse
import os
import random
from pathlib import Path

import sys

import cv2
import numpy as np

os.environ["YOLO_AUTOINSTALL"] = "False"

from ultralytics import YOLO  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import config  # noqa: E402


class BlurNoise:
    """Mild blur + noise on the uint8 BGR training image (labels unchanged)."""

    def __call__(self, labels: dict) -> dict:
        img = labels["img"]
        if random.random() < 0.3:
            img = cv2.GaussianBlur(img, (0, 0), random.uniform(0.3, 1.2))
        if random.random() < 0.3:
            n = np.random.normal(0.0, random.uniform(2.0, 8.0), img.shape)
            img = np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)
        labels["img"] = img
        return labels


def enable_log_scale() -> None:
    """Make RandomPerspective draw s log-uniformly when its scale is a (lo, hi) tuple.

    _compute_affine_matrix draws s = uniform(lo, hi) for tuples; we pin the tuple to (s, s)
    for one call with s = exp(uniform(log lo, log hi)), then restore it.
    """
    import math
    from ultralytics.data.augment import RandomPerspective
    orig = RandomPerspective._compute_affine_matrix

    def compute(self, *args, **kwargs):
        if not isinstance(self.scale, (tuple, list)):
            return orig(self, *args, **kwargs)
        lo, hi = self.scale
        s = math.exp(random.uniform(math.log(lo), math.log(hi)))
        self.scale = (s, s)
        try:
            return orig(self, *args, **kwargs)
        finally:
            self.scale = (lo, hi)

    RandomPerspective._compute_affine_matrix = compute


def enable_blur_noise() -> None:
    """Insert BlurNoise just before Format in every augmenting YOLO dataset.

    Patching build_transforms also covers the rebuild at close_mosaic; validation
    datasets (augment=False) are untouched.
    """
    from ultralytics.data.dataset import YOLODataset
    orig = YOLODataset.build_transforms

    def build_transforms(self, hyp=None):
        t = orig(self, hyp)
        if self.augment:
            t.transforms.insert(len(t.transforms) - 1, BlurNoise())
        return t

    YOLODataset.build_transforms = build_transforms


def main() -> None:
    c = config.TRAIN_DETECTOR
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=c["weights"], help="COCO-pretrained start point (Ultralytics downloads it)")
    ap.add_argument("--data", default=str(ROOT / c["data"]))
    ap.add_argument("--imgsz", type=int, default=c["imgsz"])
    ap.add_argument("--batch", type=int, default=c["batch"])
    ap.add_argument("--epochs", type=int, default=c["epochs"])
    ap.add_argument("--patience", type=int, default=c["patience"])
    ap.add_argument("--workers", type=int, default=c["workers"])
    ap.add_argument("--close-mosaic", type=int, default=c["close_mosaic"])
    ap.add_argument("--name", default="ped_v4_y26n_960_b16")
    ap.add_argument("--scale", type=float, default=None, help="symmetric: s in [1-x, 1+x] (v1 used 0.9)")
    ap.add_argument("--scale-min", type=float, default=c["scale_min"], help="zoom-out only: s in [x, 1.0]")
    ap.add_argument("--log-scale", action=argparse.BooleanOptionalAction, default=c["log_scale"],
                    help="log-uniform s in [scale-min, 1]")
    ap.add_argument("--blur-noise", action=argparse.BooleanOptionalAction, default=c["blur_noise"])
    ap.add_argument("--resume", default=None, help="path to last.pt to resume an interrupted run")
    a = ap.parse_args()

    if a.blur_noise:
        enable_blur_noise()
    if a.log_scale and a.scale is None:
        enable_log_scale()
    if a.resume:
        model = YOLO(a.resume)
        model.train(resume=True)
        return
    scale = a.scale if a.scale is not None else (a.scale_min, 1.0)
    model = YOLO(a.weights)
    model.train(
        data=a.data, imgsz=a.imgsz, batch=a.batch, epochs=a.epochs, patience=a.patience,
        workers=a.workers, close_mosaic=a.close_mosaic, seed=c["seed"], deterministic=True,
        optimizer=c["optimizer"], project=str(ROOT / "runs" / "train"), name=a.name, exist_ok=False,
        scale=scale, hsv_h=c["hsv_h"], hsv_s=c["hsv_s"], hsv_v=c["hsv_v"], fliplr=c["fliplr"], mosaic=c["mosaic"],
        plots=True,
    )


if __name__ == "__main__":
    main()
