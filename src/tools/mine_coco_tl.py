"""Mine US-style pedestrian signals and vehicle-light hard negatives from COCO train2017.

Trains a lightweight 4-class crop classifier (0: walk, 1: dont_walk, 2: countdown,
3: vehicle_or_bg) using:
  - ped_v3_dedup train boxes (classes 0, 1, 2)
  - nyc_tlony vehicle-light boxes ONLY (raw classes 0..4 -> class 3; test_nyc ped boxes untouched)
  - random background crops from ped_v3_dedup background images (class 3)

Applies the classifier to all COCO train2017 `traffic light` (class 9) boxes, writes
data/raw/coco_tl/mined_candidates.json, and saves numbered contact sheets to
runs/audit/coco_mine/ for visual QA before inclusion in ped_v4.

Run:  conda activate cv && python src/tools/mine_coco_tl.py
"""
import json
import os
import random
from collections import Counter
from pathlib import Path

os.environ["YOLO_AUTOINSTALL"] = "False"

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
COCO_TL = ROOT / "data" / "raw" / "coco_tl"
NYC_RAW = ROOT / "data" / "raw" / "nyc_tlony" / "tlony" / "data"
PED_TRAIN = ROOT / "data" / "processed" / "ped_v3_dedup"
OUT_AUDIT = ROOT / "runs" / "audit" / "coco_mine"
WEIGHTS = ROOT / "runs" / "train" / "ped_v3_y26n_960_b8" / "weights" / "best.pt"
NAMES = ["walk", "dont_walk", "countdown", "vehicle"]
CROP_SZ = 96
SEED = 0


def crop_box(im: np.ndarray, cx: float, cy: float, bw: float, bh: float, pad: float = 0.15) -> np.ndarray | None:
    H, W = im.shape[:2]
    x0 = max(0, int((cx - bw * (0.5 + pad)) * W))
    y0 = max(0, int((cy - bh * (0.5 + pad)) * H))
    x1 = min(W, int((cx + bw * (0.5 + pad)) * W))
    y1 = min(H, int((cy + bh * (0.5 + pad)) * H))
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    return im[y0:y1, x0:x1]


def gather_crop_dataset() -> list[tuple[np.ndarray, int]]:
    rng = random.Random(SEED)
    samples: list[tuple[np.ndarray, int]] = []

    # 1. Pedestrian signals from ped_v3_dedup train + random background negatives
    bg_imgs = []
    for lf in sorted((PED_TRAIN / "labels" / "train").glob("*.txt")):
        rows = [l.split() for l in lf.read_text().splitlines() if l.strip()]
        img_p = next((PED_TRAIN / "images" / "train").glob(f"{lf.stem}.*"))
        if not rows:
            bg_imgs.append(img_p)
            continue
        im = cv2.imread(str(img_p))
        if im is None:
            continue
        for r in rows:
            c = int(r[0])
            cr = crop_box(im, *map(float, r[1:5]), pad=0.12)
            if cr is not None:
                samples.append((cv2.resize(cr, (CROP_SZ, CROP_SZ)), c))

    rng.shuffle(bg_imgs)
    for img_p in bg_imgs[:600]:
        im = cv2.imread(str(img_p))
        if im is None:
            continue
        H, W = im.shape[:2]
        sz = rng.randint(48, min(H, W) // 2)
        x0, y0 = rng.randint(0, W - sz), rng.randint(0, H - sz)
        samples.append((cv2.resize(im[y0:y0 + sz, x0:x0 + sz], (CROP_SZ, CROP_SZ)), 3))

    # 2. Vehicle traffic lights from nyc_tlony (classes 0..4 ONLY; ped boxes 5..7 ignored)
    for lf in sorted((NYC_RAW / "labels" / "train").glob("*.txt")):
        rows = [l.split() for l in lf.read_text().splitlines() if l.strip()]
        veh = [list(map(float, r[1:5])) for r in rows if int(r[0]) in (0, 1, 2, 3, 4)]
        if not veh:
            continue
        im = cv2.imread(str(NYC_RAW / "images" / "train" / f"{lf.stem}.jpg"))
        if im is None:
            continue
        for box in veh:
            cr = crop_box(im, *box, pad=0.15)
            if cr is not None:
                samples.append((cv2.resize(cr, (CROP_SZ, CROP_SZ)), 3))

    print("Crop classifier train counts:", Counter(c for _, c in samples))
    return samples


class CropDS(Dataset):
    def __init__(self, items: list[tuple[np.ndarray, int]], augment: bool) -> None:
        self.items = items
        self.augment = augment

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        im, y = self.items[idx]
        if self.augment:
            if random.random() < 0.5:
                im = im[:, ::-1].copy()
            if random.random() < 0.6:  # simulate tiny distant COCO boxes (12-40 px)
                s = random.randint(12, 44)
                im = cv2.resize(cv2.resize(im, (s, s), interpolation=cv2.INTER_AREA), (CROP_SZ, CROP_SZ))
            if random.random() < 0.4:
                im = np.clip(im.astype(np.float32) * random.uniform(0.45, 1.35), 0, 255).astype(np.uint8)
        x = torch.from_numpy(im[..., ::-1].copy()).permute(2, 0, 1).float() / 255.0
        return x, y


class CropNet(nn.Module):
    def __init__(self, backbone_layers: nn.ModuleList) -> None:
        super().__init__()
        self.backbone = backbone_layers
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, 4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for m in self.backbone:
            x = m(x)
        return self.head(x)


def train_classifier(samples: list[tuple[np.ndarray, int]], device: str) -> CropNet:
    rng = random.Random(SEED)
    idx = list(range(len(samples)))
    rng.shuffle(idx)
    cut = int(0.9 * len(idx))
    tr = [samples[i] for i in idx[:cut]]
    va = [samples[i] for i in idx[cut:]]

    yolo_m = YOLO(str(WEIGHTS)).model
    backbone = nn.ModuleList([yolo_m.model[i] for i in range(11)])
    net = CropNet(backbone).to(device)

    cnt = Counter(c for _, c in tr)
    w = torch.tensor([len(tr) / (4 * max(cnt[i], 1)) for i in range(4)], device=device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss(weight=w)

    dl_tr = DataLoader(CropDS(tr, True), batch_size=64, shuffle=True, num_workers=2)
    dl_va = DataLoader(CropDS(va, False), batch_size=128, shuffle=False, num_workers=2)

    for ep in range(1, 13):
        net.train()
        for x, y in dl_tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(net(x), y)
            loss.backward()
            opt.step()
        net.eval()
        ok, n = 0, 0
        with torch.no_grad():
            for x, y in dl_va:
                p = net(x.to(device)).argmax(1).cpu()
                ok += int((p == y).sum())
                n += len(y)
        if ep in (1, 4, 8, 12):
            print(f"  crop cls ep {ep:2d}/12  val_acc={ok / n:.3f}")
    return net


def mine_coco(net: CropNet, device: str) -> None:
    stems = [Path(l.strip()).stem for l in (COCO_TL / "tl_train2017.txt").read_text().splitlines() if l.strip()]
    img_dir = COCO_TL / "images" / "train2017"
    lbl_dir = COCO_TL / "coco" / "labels" / "train2017"

    crops, meta = [], []
    per_img_max_ped: dict[str, float] = {}
    for stem in stems:
        img_p = img_dir / f"{stem}.jpg"
        lbl_p = lbl_dir / f"{stem}.txt"
        if not img_p.exists() or not lbl_p.exists():
            continue
        im = cv2.imread(str(img_p))
        if im is None:
            continue
        H, W = im.shape[:2]
        per_img_max_ped[stem] = 0.0
        for line in lbl_p.read_text().splitlines():
            r = line.split()
            if not r or int(r[0]) != 9:
                continue
            cx, cy, bw, bh = map(float, r[1:5])
            if min(bw * W, bh * H) < 10:
                continue
            cr = crop_box(im, cx, cy, bw, bh, pad=0.15)
            if cr is None:
                continue
            crops.append(cv2.resize(cr, (CROP_SZ, CROP_SZ)))
            meta.append((stem, cx, cy, bw, bh, round(bh * H, 1)))

    print(f"Scoring {len(crops)} COCO train2017 traffic-light boxes (>=10px) across {len(per_img_max_ped)} images...")
    net.eval()
    probs_all = []
    with torch.no_grad():
        for i in range(0, len(crops), 256):
            batch = np.stack(crops[i:i + 256])[..., ::-1].copy()
            t = torch.from_numpy(batch).permute(0, 3, 1, 2).float().to(device) / 255.0
            probs_all.append(torch.softmax(net(t), dim=1).cpu().numpy())
    probs = np.concatenate(probs_all, axis=0)

    by_cls: dict[int, list] = {0: [], 1: [], 2: []}
    img_ped_boxes: dict[str, list] = {}
    for idx, (stem, cx, cy, bw, bh, hpx) in enumerate(meta):
        p = probs[idx]
        ped_p = float(1.0 - p[3])
        if ped_p > per_img_max_ped[stem]:
            per_img_max_ped[stem] = ped_p
        cls = int(p[:3].argmax())
        cls_p = float(p[cls])
        if ped_p >= 0.50 and cls_p >= 0.45:
            by_cls[cls].append((cls_p, idx, stem, cx, cy, bw, bh, hpx))
            img_ped_boxes.setdefault(stem, []).append({"cls": cls, "prob": round(cls_p, 4),
                                                       "box": [cx, cy, bw, bh], "h_px": hpx, "crop_idx": idx})

    OUT_AUDIT.mkdir(parents=True, exist_ok=True)
    for cls in (0, 1, 2):
        items = sorted(by_cls[cls], key=lambda x: -x[0])
        print(f"  candidate {NAMES[cls]:<10}: {len(items)}")
        for page in range(0, min(len(items), 384), 96):
            chunk = items[page:page + 96]
            tiles = []
            for rank, (prob, idx, stem, cx, cy, bw, bh, hpx) in enumerate(chunk, page):
                t = crops[idx].copy()
                cv2.putText(t, f"{rank}:{prob:.2f}", (2, 13), 0, 0.36, (0, 255, 255), 1)
                cv2.putText(t, f"{int(hpx)}px", (2, 90), 0, 0.36, (180, 255, 180), 1)
                tiles.append(t)
            tiles += [np.zeros((CROP_SZ, CROP_SZ, 3), np.uint8)] * (-len(tiles) % 12)
            grid = np.vstack([np.hstack(tiles[i:i + 12]) for i in range(0, len(tiles), 12)])
            cv2.imwrite(str(OUT_AUDIT / f"{NAMES[cls]}_p{page // 96}.jpg"), grid)

    hard_neg_stems = sorted(s for s, mp in per_img_max_ped.items() if mp < 0.20)
    out = {
        "counts": {NAMES[c]: len(by_cls[c]) for c in (0, 1, 2)},
        "ped_images": len(img_ped_boxes),
        "hard_neg_images": len(hard_neg_stems),
        "candidates": {
            NAMES[c]: [
                {"rank": r, "stem": s, "prob": round(p, 4), "h_px": h, "box": [cx, cy, bw, bh]}
                for r, (p, _, s, cx, cy, bw, bh, h) in enumerate(sorted(by_cls[c], key=lambda x: -x[0]))
            ]
            for c in (0, 1, 2)
        },
        "hard_neg_stems": hard_neg_stems,
    }
    (COCO_TL / "mined_candidates.json").write_text(json.dumps(out, indent=1))
    print(f"Wrote {COCO_TL.relative_to(ROOT)}/mined_candidates.json "
          f"(ped_images={len(img_ped_boxes)}, hard_neg_images={len(hard_neg_stems)})")


def main() -> None:
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    samples = gather_crop_dataset()
    net = train_classifier(samples, device)
    mine_coco(net, device)


if __name__ == "__main__":
    main()
