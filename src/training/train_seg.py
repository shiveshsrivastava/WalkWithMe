"""Curb gating, step 2: train a small walkable-surface segmentation model on SANPO.

Purpose: tell the app when the user is at a curb or on a crosswalk, so signal announcements are
made there and not from mid-block (see configs/curb_zones_seattle_3min_v1.json).

Data: data/raw/sanpo (src/tools/download_sanpo.py): human-annotated SANPO-Real frames, 1280x720,
masks with the 31 original SANPO ids. Official session-disjoint splits: train (7,229) / test (1,804).

Classes (SANPO ids -> ours):
    0 other     everything else
    1 road      1
    2 curb      2
    3 sidewalk  3 sidewalk, 6 paved trail, 17 other walkable surface
    4 crosswalk 5
    255 ignore  0 unlabeled

Model: LR-ASPP head on a dilated MobileNetV3-Small (ImageNet init, cached torchvision weights;
output stride 16, low-level skip at stride 8). Input 288x512 (W x H) portrait RGB: SANPO cameras
have a ~70 deg vertical field of view, close to a phone held upright (~73 deg), so full-height
portrait crops of the landscape frames look like phone frames. Every op runs on the LiteRT GPU.

Augmentation: portrait crop of U(0.7, 1.0) x frame height (aspect 9:16 +-10%), anywhere along the
width; horizontal flip; brightness / contrast / saturation jitter, including darker, flatter
images like the phone's tone-mapped HDR frames; no hue shift. Test: centred full-height crop.

Loss: cross-entropy with class weights ~ 1/sqrt(pixel frequency) (curb is 0.6% of pixels).
Selection: mean IoU over road, curb, sidewalk, crosswalk on the SANPO test split.

v2 (--classes v2): other / sidewalk / crosswalk only (road and curb folded into other: the gate only
needs crosswalk, the overlay sidewalk + crosswalk), optional non-dilated backbone (--no-dilate: output
stride 32 for the high-level branch, ~4x cheaper last stages), and phone-like tone augmentation
(darker frames with compressed highlights, like the phone's tone-mapped HDR video).

Run:  conda activate cv && python src/training/train_seg.py [--smoke]
      python src/training/train_seg.py --classes v2 --no-dilate --name v2_nodil
      python src/training/train_seg.py --classes v2 --no-dilate --backbone large --name v2_large
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
SANPO = ROOT / "data" / "raw" / "sanpo"
OUT = ROOT / "runs" / "seg" / "v1"
CLASSES = ("other", "road", "curb", "sidewalk", "crosswalk")  # v1; set_classes("v2") switches
EVAL_CLASSES = (1, 2, 3, 4)
IGNORE = 255
W, H = 288, 512
sys.path.insert(0, str(ROOT / "src"))
from model import build_segmentation_model  # noqa: E402
from utils import MEAN, STD, normalize  # noqa: E402

LUT = np.zeros(256, np.uint8)  # SANPO id -> our class
LUT[0] = IGNORE
LUT[1] = 1
LUT[2] = 2
LUT[[3, 6, 17]] = 3
LUT[5] = 4
TONE_AUG = False


def set_classes(version: str) -> None:
    """v1: other road curb sidewalk crosswalk | v2: other sidewalk crosswalk."""
    global CLASSES, EVAL_CLASSES, LUT, TONE_AUG
    LUT = np.zeros(256, np.uint8)
    LUT[0] = IGNORE
    if version == "v2":
        CLASSES, EVAL_CLASSES = ("other", "sidewalk", "crosswalk"), (1, 2)
        LUT[[3, 6, 17]] = 1
        LUT[5] = 2
        TONE_AUG = True
    else:
        CLASSES, EVAL_CLASSES = ("other", "road", "curb", "sidewalk", "crosswalk"), (1, 2, 3, 4)
        LUT[1], LUT[2], LUT[5] = 1, 2, 4
        LUT[[3, 6, 17]] = 3


def portrait_crop(img, mask, frac, aspect, cx_frac):
    h, w = mask.shape
    ch = int(round(frac * h))
    cw = min(w, int(round(ch * aspect)))
    y0 = random.randint(0, h - ch) if ch < h else 0
    x0 = int(round(cx_frac * (w - cw)))
    img = img[y0:y0 + ch, x0:x0 + cw]
    mask = mask[y0:y0 + ch, x0:x0 + cw]
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)
    return img, mask


class SanpoSeg(Dataset):
    def __init__(self, split: str, train: bool, limit: int | None = None):
        rows = [r for r in csv.DictReader(open(SANPO / "manifest.csv")) if r["split"] == split]
        if limit:
            random.Random(0).shuffle(rows)
            rows = rows[:limit]
        self.rows, self.split, self.train = rows, split, train
        self.lut, self.tone_aug = LUT.copy(), TONE_AUG  # carried into DataLoader workers

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = cv2.imread(str(SANPO / "images" / self.split / f"{r['stem']}.jpg"))
        mask = self.lut[cv2.imread(str(SANPO / "masks" / self.split / f"{r['stem']}.png"), cv2.IMREAD_UNCHANGED)]
        if self.train:
            img, mask = portrait_crop(img, mask, random.uniform(0.7, 1.0), 9 / 16 * random.uniform(0.9, 1.1),
                                      random.random())
            if random.random() < 0.5:
                img, mask = img[:, ::-1], mask[:, ::-1]
            img = img.astype(np.float32)
            gray = img.mean(axis=2, keepdims=True)
            img = gray + (img - gray) * random.uniform(0.6, 1.3)          # saturation
            img = (img - img.mean()) * random.uniform(0.7, 1.3) + img.mean()  # contrast
            img = img * random.uniform(0.65, 1.25)                           # brightness
            if self.tone_aug and random.random() < 0.5:
                # phone-like tone mapping: highlights compressed, overall darker and flatter
                x = np.clip(img, 0, 255) / 255.0
                knee = random.uniform(0.55, 0.8)
                top = random.uniform(0.82, 0.95)
                x = np.where(x > knee, knee + (x - knee) * (top - knee) / (1 - knee), x)
                img = x * 255.0
            img = np.clip(img, 0, 255).astype(np.uint8)
        else:
            img, mask = portrait_crop(img, mask, 1.0, 9 / 16, 0.5)
        return normalize(np.ascontiguousarray(img)), torch.from_numpy(np.ascontiguousarray(mask).astype(np.int64))


def class_weights(ds: SanpoSeg, n: int = 400) -> torch.Tensor:
    cnt = np.zeros(len(CLASSES))
    rows = random.Random(1).sample(ds.rows, min(n, len(ds.rows)))
    for r in rows:
        m = ds.lut[cv2.imread(str(SANPO / "masks" / ds.split / f"{r['stem']}.png"), cv2.IMREAD_UNCHANGED)]
        cnt += np.bincount(m[m != IGNORE].ravel(), minlength=len(CLASSES))[: len(CLASSES)]
    freq = cnt / cnt.sum()
    w = 1 / np.sqrt(freq + 1e-6)
    w = w / w.mean()
    print("pixel freq:", {c: round(float(f), 4) for c, f in zip(CLASSES, freq)})
    print("class weights:", {c: round(float(x), 2) for c, x in zip(CLASSES, w)})
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval()
    conf = torch.zeros(len(CLASSES), len(CLASSES), dtype=torch.long, device=dev)
    for x, y in loader:
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            p = model(x)["out"].argmax(1)
        k = y != IGNORE
        conf += torch.bincount(y[k] * len(CLASSES) + p[k], minlength=len(CLASSES) ** 2).view(len(CLASSES), -1)
    conf = conf.double()
    iou = conf.diag() / (conf.sum(0) + conf.sum(1) - conf.diag()).clamp(min=1)
    rec = conf.diag() / conf.sum(1).clamp(min=1)
    prec = conf.diag() / conf.sum(0).clamp(min=1)
    out = {c: {"iou": round(float(iou[i]), 4), "recall": round(float(rec[i]), 4), "precision": round(float(prec[i]), 4)}
           for i, c in enumerate(CLASSES)}
    out["miou_eval"] = round(float(iou[list(EVAL_CLASSES)].mean()), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--smoke", action="store_true", help="2 epochs on a few hundred images")
    ap.add_argument("--classes", choices=["v1", "v2"], default="v1")
    ap.add_argument("--no-dilate", action="store_true", help="non-dilated backbone (output stride 32): faster")
    ap.add_argument("--backbone", choices=["small", "large"], default="small", help="MobileNetV3 size")
    ap.add_argument("--name", default="v1", help="run name under runs/seg/")
    a = ap.parse_args()
    set_classes(a.classes)
    random.seed(0)
    torch.manual_seed(0)
    dev = torch.device("cuda")

    lim_tr, lim_te = (256, 128) if a.smoke else (None, None)
    epochs = 2 if a.smoke else a.epochs
    out = OUT.parent / ("smoke" if a.smoke else a.name)
    out.mkdir(parents=True, exist_ok=True)

    tr = SanpoSeg("train", True, lim_tr)
    te = SanpoSeg("test", False, lim_te)
    print(f"train {len(tr)}  test {len(te)}")
    dl_tr = DataLoader(tr, a.bs, shuffle=True, num_workers=a.workers, pin_memory=True, drop_last=True,
                       persistent_workers=True)
    dl_te = DataLoader(te, a.bs, shuffle=False, num_workers=a.workers, pin_memory=True)

    model = build_segmentation_model(len(CLASSES), dilated=not a.no_dilate, backbone_name=a.backbone).to(dev)
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")
    crit = nn.CrossEntropyLoss(weight=class_weights(tr).to(dev), ignore_index=IGNORE)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = epochs * len(dl_tr)
    warm = min(500, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler()

    best, log = -1.0, []
    for ep in range(epochs):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, y in dl_tr:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = crit(model(x)["out"].float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
            n += 1
        res = evaluate(model, dl_te, dev)
        res.update(epoch=ep + 1, loss=round(tot / max(n, 1), 4), sec=round(time.time() - t0, 1))
        log.append(res)
        ious = " ".join(f"{c} {res[c]['iou']:.3f}" for c in CLASSES[1:])
        print(f"ep {ep + 1:2d} loss {res['loss']:.3f} | test IoU {ious} | mIoU {res['miou_eval']:.3f} | {res['sec']}s",
              flush=True)
        if res["miou_eval"] > best:
            best = res["miou_eval"]
            torch.save({"model": model.state_dict(), "classes": CLASSES, "dilated": not a.no_dilate,
                        "class_set": a.classes, "backbone": a.backbone, "w": W, "h": H, "mean": MEAN.tolist(),
                        "std": STD.tolist(), "epoch": ep + 1, "test": res}, out / "best.pt")
        json.dump(log, open(out / "log.json", "w"), indent=1)
    print(f"best mIoU {best:.3f} -> {out / 'best.pt'}")


if __name__ == "__main__":
    main()
