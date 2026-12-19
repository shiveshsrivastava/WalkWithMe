"""Helper functions shared by training, evaluation and the demo.

Crops:    square_crop, window, crop_for_classifier  (identical for training crops and inference)
Tensors:  normalize                                 (BGR uint8 -> ImageNet-normalised CHW float tensor)
Gating:   region_fractions, Hysteresis              (curb gate / detector gate from the segmentation map)
I/O:      ensure_weights, list_images, to_portrait
Drawing:  draw_result
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch

import config

MEAN = np.array([0.485, 0.456, 0.406], np.float32)  # ImageNet statistics, used by both MobileNets
STD = np.array([0.229, 0.224, 0.225], np.float32)
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


# ---------------------------------------------------------------------------------------- crops
def square_crop(bgr: np.ndarray, xyxy, ctx: float = config.CROP_STORE_CTX,
                out_px: int = config.CROP_STORE_PX) -> np.ndarray:
    """Square window of ctx x the longer box side around the box centre, resampled to out_px.

    Pixels outside the frame become letterbox grey (114). Used to build the training crops
    (src/tools/build_crops.py) and, at inference, on the full-resolution frame.
    """
    x0, y0, x1, y1 = xyxy
    side = max(x1 - x0, y1 - y0, 4.0) * ctx
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    s = out_px / side
    M = np.array([[s, 0, out_px / 2 - s * cx], [0, s, out_px / 2 - s * cy]], dtype=np.float32)
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    return cv2.warpAffine(bgr, M, (out_px, out_px), flags=interp,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114))


def window(crop: np.ndarray, ctx: float, dx: float, dy: float, out_px: int,
           ctx_stored: float = config.CROP_STORE_CTX) -> np.ndarray:
    """Cut a square of ctx x box side from a stored crop (box = central 1/ctx_stored), shifted by (dx, dy) box sides.

    Training draws ctx and (dx, dy) at random (jitter); inference uses ctx = 2.0 and no shift.
    """
    S = crop.shape[0]
    box = S / ctx_stored
    side = ctx * box
    cx, cy = S / 2 + dx * box, S / 2 + dy * box
    s = out_px / side
    M = np.array([[s, 0, out_px / 2 - s * cx], [0, s, out_px / 2 - s * cy]], np.float32)
    return cv2.warpAffine(crop, M, (out_px, out_px), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114))


def crop_for_classifier(bgr: np.ndarray, xyxy, ctx: float = config.CROP_CTX, px: int = config.CROP_PX) -> np.ndarray:
    """The classifier's input for one box: 3x crop at 144 px, then the centred 2x window at 96 px."""
    return window(square_crop(bgr, xyxy), ctx, 0.0, 0.0, px)


def normalize(bgr: np.ndarray) -> torch.Tensor:
    """BGR uint8 image -> RGB, /255, ImageNet mean/std, CHW float tensor."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy(((rgb - MEAN) / STD).transpose(2, 0, 1).copy())


# ---------------------------------------------------------------------------------------- gating
def region_fractions(cls_map: np.ndarray, classes: tuple[str, ...], cls: str = "crosswalk",
                     regions: dict = config.SEG_REGIONS) -> dict[str, float]:
    """Share of pixels of class `cls` in each region of the class map."""
    h, w = cls_map.shape
    k = classes.index(cls)
    out = {}
    for name, (x0, x1, y0, y1) in regions.items():
        r = cls_map[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
        out[name] = float((r == k).mean()) if r.size else 0.0
    return out


class Hysteresis:
    """Opens when the raw condition holds in >= k of the last m samples; closes close_sec after the last one."""

    def __init__(self, k: int, m: int, close_sec: float) -> None:
        self.k, self.m, self.close_sec = k, m, close_sec
        self.hist: list[bool] = []
        self.last_raw_t = -1e9
        self.is_open = False

    def update(self, t: float, raw: bool) -> bool:
        self.hist = (self.hist + [bool(raw)])[-self.m:]
        if raw:
            self.last_raw_t = t
        if not self.is_open and sum(self.hist) >= self.k:
            self.is_open = True
        elif self.is_open and t - self.last_raw_t > self.close_sec - 1e-6:
            self.is_open = False
        return self.is_open


# ---------------------------------------------------------------------------------------- I/O
def ensure_weights(names: dict[str, str] = config.WEIGHTS, folder: Path = config.CHECKPOINTS) -> dict[str, Path]:
    """Return local paths of the three checkpoints, downloading missing ones from the GitHub release."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for key, fname in names.items():
        dst = folder / fname
        if not dst.exists():
            url = f"{config.RELEASE_URL}/{fname}"
            print(f"downloading {fname} from {url}")
            tmp = dst.with_suffix(dst.suffix + ".part")
            try:
                urllib.request.urlretrieve(url, tmp)
            except OSError as e:  # URLError / HTTPError
                tmp.unlink(missing_ok=True)
                raise SystemExit(f"could not download {url}: {e}\n"
                                 f"download the weights by hand into {folder} (see checkpoints/README.md)")
            tmp.rename(dst)
        paths[key] = dst
    return paths


def list_images(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(p for p in path.iterdir() if p.suffix.lower() in IMG_EXT)


def to_portrait(bgr: np.ndarray) -> np.ndarray:
    """The phone is held upright; landscape video frames are rotated to portrait."""
    return cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE) if bgr.shape[1] > bgr.shape[0] else bgr


# ---------------------------------------------------------------------------------------- drawing
SEG_COLORS = {"sidewalk": (80, 200, 80), "crosswalk": (230, 200, 0)}  # BGR: green, cyan
STATE_COLORS = {"walk": (80, 220, 80), "dont_walk": (40, 110, 255), "countdown": (255, 160, 40),
                "unlit_or_back": (160, 160, 160), "not_signal": (160, 160, 160)}


def draw_result(bgr: np.ndarray, cls_map: np.ndarray | None, seg_classes: tuple[str, ...] | None,
                boxes: list[dict], banner: str, out_w: int = 1080) -> np.ndarray:
    """Downscaled frame with the segmentation overlay, labelled boxes and a status banner."""
    H, W = bgr.shape[:2]
    s = out_w / W
    img = cv2.resize(bgr, (out_w, int(round(H * s))), interpolation=cv2.INTER_AREA)
    if cls_map is not None:
        m = cv2.resize(cls_map, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        over = img.copy()
        for name, col in SEG_COLORS.items():
            if name in seg_classes:
                over[m == seg_classes.index(name)] = col
        img = cv2.addWeighted(img, 0.6, over, 0.4, 0)
    for b in boxes:
        x0, y0, x1, y1 = [int(round(v * s)) for v in b["xyxy"]]
        col = STATE_COLORS.get(b["state"], (255, 255, 255))
        cv2.rectangle(img, (x0, y0), (x1, y1), col, 3)
        label = f"{b['state']} {b['prob']:.2f}"
        cv2.putText(img, label, (x0, max(18, y0 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, label, (x0, max(18, y0 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (img.shape[1], 54), (0, 0, 0), -1)
    cv2.putText(img, banner, (12, 37), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    return img
