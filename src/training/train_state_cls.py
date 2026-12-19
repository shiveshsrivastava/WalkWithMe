"""Two-stage pipeline, piece 2b: train the signal STATE classifier on crops_v1.

Model: MobileNetV3-Small (ImageNet init, cached torchvision weights), 96x96 RGB input, 5 classes:
    0 walk | 1 dont_walk | 2 countdown | 3 unlit_or_back | 4 not_signal

Each stored crop is CTX=3x the box (box = central third). Training re-crops a window of
U(1.6, 2.6) x box side with the centre shifted by up to +-15% of the box, to mimic noisy detector
boxes; val/test use a fixed 2.0x centred window. Photometric jitter keeps hue fixed (orange vs white
is a real cue). No flips (countdown digits sit on one side of the hand).

Safety reporting: besides accuracy, the val report gives the FALSE-WALK rate (share of non-walk
crops predicted walk) at several walk-probability thresholds, and the walk recall at each.

Run:  conda activate cv && python src/training/train_state_cls.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[2]
CROPS = ROOT / "data" / "processed" / "crops_v1"
sys.path.insert(0, str(ROOT / "src"))
import config  # noqa: E402
from model import build_state_classifier  # noqa: E402
from utils import MEAN, STD, normalize, window  # noqa: E402

CLASSES = config.STATES
WALK = 0


class CropDataset(Dataset):
    def __init__(self, rows: list[dict], train: bool, px: int) -> None:
        self.rows, self.train, self.px = rows, train, px
        self.cache: dict[int, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.rows)

    def _img(self, i: int) -> np.ndarray:
        if i not in self.cache:
            self.cache[i] = cv2.imread(str(CROPS / self.rows[i]["file"]))
        return self.cache[i]

    def __getitem__(self, i: int):
        crop = self._img(i)
        y = CLASSES.index(self.rows[i]["cls"])
        if not self.train:
            return normalize(window(crop, 2.0, 0.0, 0.0, self.px)), y
        r = random.random
        img = window(crop, 1.6 + r(), (r() - 0.5) * 0.3, (r() - 0.5) * 0.3, self.px)
        img = img.astype(np.float32)
        img = img * (0.6 + 0.8 * r()) + (r() - 0.5) * 60  # contrast, brightness
        hsv = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 1] *= 0.7 + 0.6 * r()  # saturation only; hue untouched
        img = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
        if r() < 0.3:
            img = cv2.GaussianBlur(img, (0, 0), 0.3 + 1.0 * r())
        if r() < 0.3:
            img = np.clip(img + np.random.normal(0, 2 + 6 * r(), img.shape), 0, 255).astype(np.uint8)
        return normalize(img), y


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, dev) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    P, Y = [], []
    for x, y in loader:
        P.append(torch.softmax(model(x.to(dev)), 1).cpu().numpy())
        Y.append(y.numpy())
    return np.concatenate(P), np.concatenate(Y)


def report(P: np.ndarray, Y: np.ndarray) -> dict:
    pred = P.argmax(1)
    cm = np.zeros((len(CLASSES), len(CLASSES)), int)
    for t, p in zip(Y, pred):
        cm[t, p] += 1
    recall = {c: round(cm[i, i] / max(cm[i].sum(), 1), 4) for i, c in enumerate(CLASSES)}
    nonwalk = Y != WALK
    fw = {}
    for thr in (0.5, 0.7, 0.9, 0.95):
        is_walk = (P[:, WALK] >= thr) & (pred == WALK)
        fw[str(thr)] = {"false_walk_rate": round(float(is_walk[nonwalk].mean()), 4),
                        "false_walk_n": int(is_walk[nonwalk].sum()),
                        "walk_recall": round(float(is_walk[~nonwalk].mean()), 4)}
    return {"acc": round(float((pred == Y).mean()), 4), "macro_recall": round(float(np.mean(list(recall.values()))), 4),
            "recall": recall, "false_walk": fw, "confusion": cm.tolist(), "n": int(len(Y))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--px", type=int, default=96)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "state_cls" / "v1")
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)

    rows = list(csv.DictReader(open(CROPS / "manifest.csv")))
    tr = [r for r in rows if r["split"] == "train"]
    va = [r for r in rows if r["split"] == "val"]
    print("train", Counter(r["cls"] for r in tr))
    print("val  ", Counter(r["cls"] for r in va))

    # Balanced sampling: each class drawn equally often per epoch.
    cnt = Counter(r["cls"] for r in tr)
    weights = [1.0 / cnt[r["cls"]] for r in tr]
    sampler = WeightedRandomSampler(weights, num_samples=len(tr), replacement=True)
    dl_tr = DataLoader(CropDataset(tr, True, a.px), batch_size=a.batch, sampler=sampler,
                       num_workers=a.workers, persistent_workers=a.workers > 0)
    dl_va = DataLoader(CropDataset(va, False, a.px), batch_size=256, num_workers=a.workers)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_state_classifier(len(CLASSES)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * len(dl_tr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / 200) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    a.out.mkdir(parents=True, exist_ok=True)
    best, hist = -1.0, []
    for ep in range(1, a.epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for x, y in dl_tr:
            x, y = x.to(dev), y.to(dev)
            loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            tot += float(loss) * len(y); n += len(y)
        P, Y = predict(model, dl_va, dev)
        rep = report(P, Y)
        # Select on macro recall, but never prefer a checkpoint with more false walks at p>=0.5.
        score = rep["macro_recall"] - 2.0 * rep["false_walk"]["0.5"]["false_walk_rate"]
        hist.append({"epoch": ep, "loss": round(tot / n, 4), "score": round(score, 4), **{k: rep[k] for k in ("acc", "macro_recall")},
                     "false_walk_0.5": rep["false_walk"]["0.5"]["false_walk_n"]})
        print(f"ep {ep:2d} loss {tot / n:.3f} | val acc {rep['acc']:.3f} macroR {rep['macro_recall']:.3f} "
              f"| false walks@0.5 {rep['false_walk']['0.5']['false_walk_n']} | {rep['recall']}", flush=True)
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "classes": CLASSES, "px": a.px, "ctx": 2.0,
                        "mean": MEAN.tolist(), "std": STD.tolist(), "epoch": ep}, a.out / "best.pt")
            (a.out / "val_report.json").write_text(json.dumps({"epoch": ep, **rep}, indent=1))
    (a.out / "history.json").write_text(json.dumps(hist, indent=1))
    print("best", json.loads((a.out / "val_report.json").read_text())["epoch"], "->", a.out)


if __name__ == "__main__":
    main()
