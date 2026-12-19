"""Two-stage pipeline, piece 2a: build the crop dataset for the signal STATE classifier.

The stage-1 detector (ped_v4, one box per housing) proposes boxes; the classifier sees a square crop
around each proposal, taken from the full-resolution frame, and says:
    0 walk | 1 dont_walk | 2 countdown | 3 unlit_or_back | 4 not_signal

Sources (splits follow ped_v4's leak-free train/val groups; everything else goes to train):
  A. ped_v4 train/val label boxes -> walk / dont_walk / countdown (incl. Seattle crossing 1, 4K frames).
  B. ped_v4 background images (empty label file): detector proposals at low conf -> not_signal.
  C. NYC tlony full-res photos: pedred/pedgreen -> dont_walk/walk, pedunknown (unlit / back / side) ->
     unlit_or_back, vehicle lights -> not_signal. ~20% of photos go to val.
  E. COCO traffic-light boxes in the verified signal-free COCO images (vehicle lights) -> not_signal.
  D. Seattle recording, unused stretches 145-218 s and 247-282 s of the 3-min clip, at --seattle-fps:
     detector proposals -> review pile (data/processed/crops_v1/review/), sorted by eye into classes via
     configs/crops_review_v1.json and applied on the next run.
Held out, never read here: crossing 2 (282-325 s), the Pixel photos, the test negative ranges of the
full recording (data/seattle/labels/pixel_day_gt.json).

Crops are squares of side CTX x the box's longer side, centred on the box, stored at CROP_PX; the
box itself spans CROP_PX / CTX px in the centre. The training loader re-crops tighter with jitter.

Run:  conda activate cv && python src/tools/build_crops.py
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import zlib
from collections import Counter
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "False")

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PED = ROOT / "data" / "processed" / "ped_v4"
NYC = ROOT / "data" / "raw" / "nyc_tlony" / "tlony" / "data"
CLIP = ROOT / "data" / "seattle" / "seattle_3min_145_325.mp4"
CLIP_T0 = 145.0
SEATTLE_RANGES = [(145.0, 218.0), (247.0, 282.0)]  # unused by train (crossing 1) and test (crossing 2)
OUT = ROOT / "data" / "processed" / "crops_v1"
REVIEW_JSON = ROOT / "configs" / "crops_review_v1.json"
WEIGHTS = ROOT / "runs" / "train" / "ped_v4_y26n_960_b16" / "weights" / "best.pt"

sys.path.insert(0, str(ROOT / "src"))
import config  # noqa: E402
from utils import square_crop  # noqa: E402  (3x box, 144 px: config.CROP_STORE_CTX / CROP_STORE_PX)

CLASSES = config.STATES
MIN_BOX_PX = 8.0
COCO_TL = ROOT / "data" / "raw" / "coco_tl"
COCO_TRAFFIC_LIGHT = 9
# NYC tlony: 0 red, 1 green, 2 yellow, 3 redyellow, 4 unknown (vehicle lights) | 5 pedred, 6 pedgreen, 7 pedunknown
NYC_CLASS = {5: "dont_walk", 6: "walk", 7: "unlit_or_back"}


def yolo_boxes(label: Path, w: int, h: int) -> list[tuple[int, list[float]]]:
    out = []
    if label.exists():
        for line in label.read_text().split("\n"):
            p = line.split()
            if len(p) >= 5:
                c, cx, cy, bw, bh = int(p[0]), *map(float, p[1:5])
                out.append((c, [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]))
    return out


class Writer:
    def __init__(self, out: Path) -> None:
        self.out, self.rows, self.n = out, [], Counter()

    def add(self, crop: np.ndarray, split: str, cls: str, source: str, image: str, xyxy, conf: float = -1.0) -> str:
        name = f"{source}_{self.n[source]:06d}.jpg"
        self.n[source] += 1
        sub = self.out / split / cls
        sub.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(sub / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        self.rows.append({"split": split, "cls": cls, "file": f"{split}/{cls}/{name}", "source": source,
                          "image": image, "box": json.dumps([round(v, 1) for v in xyxy]), "det_conf": round(conf, 3)})
        return name


def contact_sheet(paths: list[Path], dst: Path, cols: int = 12, px: int = 120) -> None:
    tiles = []
    for i, p in enumerate(paths):
        t = cv2.resize(cv2.imread(str(p)), (px, px))
        cv2.putText(t, str(i), (2, 12), 0, 0.4, (0, 255, 255), 1)
        tiles.append(t)
    while len(tiles) % cols:
        tiles.append(np.zeros((px, px, 3), np.uint8))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    for k in range(0, len(rows), 10):  # 10 rows (120 tiles) per sheet
        cv2.imwrite(str(dst.with_name(f"{dst.stem}_{k // 10}.jpg")), np.vstack(rows[k:k + 10]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, default=WEIGHTS)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--bg-conf", type=float, default=0.01, help="proposal conf on background images")
    ap.add_argument("--bg-max-per-image", type=int, default=3)
    ap.add_argument("--seattle-fps", type=float, default=2.0)
    ap.add_argument("--seattle-conf", type=float, default=0.03)
    ap.add_argument("--no-nyc", action="store_true", help="skip NYC pedunknown -> unlit_or_back")
    a = ap.parse_args()

    from ultralytics import YOLO
    det = YOLO(str(a.weights), task="detect")

    def propose(bgr: np.ndarray, conf: float) -> list[tuple[list[float], float]]:
        r = det.predict(bgr, imgsz=a.imgsz, conf=conf, verbose=False)[0]
        return [(b.tolist(), float(s)) for b, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())]

    if OUT.exists():
        import shutil
        shutil.rmtree(OUT)
    w = Writer(OUT)
    names = {0: "walk", 1: "dont_walk", 2: "countdown"}

    # A + B: ped_v4 train / val
    for split in ("train", "val"):
        imgs = sorted((PED / "images" / split).iterdir())
        for i, ip in enumerate(imgs):
            bgr = cv2.imread(str(ip))
            if bgr is None:
                continue
            h, wd = bgr.shape[:2]
            lab = PED / "labels" / split / (ip.stem + ".txt")
            boxes = yolo_boxes(lab, wd, h)
            src = ip.name.split("__")[0]
            for c, xyxy in boxes:
                w.add(square_crop(bgr, xyxy), split, names[c], f"ped_{src}", ip.name, xyxy)
            if lab.exists() and not boxes:  # background image
                props = sorted(propose(bgr, a.bg_conf), key=lambda p: -p[1])[: a.bg_max_per_image]
                for xyxy, s in props:
                    w.add(square_crop(bgr, xyxy), split, "not_signal", f"bg_{src}", ip.name, xyxy, s)
            if i % 1000 == 0:
                print(f"[{split}] {i}/{len(imgs)}", flush=True)

    # C + E: NYC full-res photos: ped signals by state, pedunknown -> unlit_or_back, vehicle lights ->
    # not_signal. ~20% of photos (stable hash of the file name) go to val.
    if not a.no_nyc:
        cfg = json.loads(REVIEW_JSON.read_text()) if REVIEW_JSON.exists() else {}
        nyc_drop = set(cfg.get("nyc_unknown_drop", []))  # pedunknown boxes that show a lit icon
        for lab in sorted((NYC / "labels").glob("*/*.txt")):
            cand = list((NYC / "images" / lab.parent.name).glob(lab.stem + ".*"))
            if not cand:
                continue
            split = "val" if zlib.crc32(lab.stem.encode()) % 5 == 0 else "train"
            bgr = cv2.imread(str(cand[0]))
            h, wd = bgr.shape[:2]
            for c, xyxy in yolo_boxes(lab, wd, h):
                if min(xyxy[2] - xyxy[0], xyxy[3] - xyxy[1]) < MIN_BOX_PX:
                    continue
                cls = NYC_CLASS.get(c, "not_signal")
                key = f"{cand[0].name}|{json.dumps([round(v, 1) for v in xyxy])}"
                if cls == "unlit_or_back" and key in nyc_drop:
                    continue
                w.add(square_crop(bgr, xyxy), split, cls, f"nyc_{cls}", cand[0].name, xyxy)

    # E: COCO traffic-light boxes in the verified signal-free (hard-negative) COCO images: vehicle lights.
    hard = json.loads((COCO_TL / "verified_ped.json").read_text())["hard_neg_stems"]
    for stem in hard:
        lab = COCO_TL / "coco" / "labels" / "train2017" / f"{stem}.txt"
        ip = COCO_TL / "images" / "train2017" / f"{stem}.jpg"
        if not (lab.exists() and ip.exists()):
            continue
        ped_split = "val" if (PED / "images" / "val" / f"coco__{stem}.jpg").exists() else "train"
        bgr = cv2.imread(str(ip))
        h, wd = bgr.shape[:2]
        for c, xyxy in yolo_boxes(lab, wd, h):
            if c == COCO_TRAFFIC_LIGHT and min(xyxy[2] - xyxy[0], xyxy[3] - xyxy[1]) >= MIN_BOX_PX:
                w.add(square_crop(bgr, xyxy), ped_split, "not_signal", "coco_vehicle_light", ip.name, xyxy)

    # D: Seattle unused stretches -> review pile (or classes, once reviewed)
    review = json.loads(REVIEW_JSON.read_text()) if REVIEW_JSON.exists() else {}
    cap = cv2.VideoCapture(str(CLIP))
    fps = cap.get(cv2.CAP_PROP_FPS)
    rev_dir = OUT / "review"
    rev_dir.mkdir(parents=True, exist_ok=True)
    rev_rows, rev_paths = [], []
    for t0, t1 in SEATTLE_RANGES:
        t = t0
        while t < t1:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round((t - CLIP_T0) * fps)))
            ok, bgr = cap.read()
            if ok:
                if bgr.shape[1] > bgr.shape[0]:
                    bgr = cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
                for xyxy, s in propose(bgr, a.seattle_conf):
                    key = f"t{t:.1f}_x{int(xyxy[0])}_y{int(xyxy[1])}"
                    crop = square_crop(bgr, xyxy)
                    p = rev_dir / f"{key}.jpg"
                    cv2.imwrite(str(p), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    rev_rows.append({"key": key, "t": round(t, 2), "box": [round(v, 1) for v in xyxy], "det_conf": round(s, 3)})
                    rev_paths.append(p)
                    cls = review.get(key)
                    if cls in CLASSES:
                        w.add(crop, "train", cls, "seattle_mined", f"clip_t{t:.1f}", xyxy, s)
            t += 1.0 / a.seattle_fps
    (rev_dir / "candidates.json").write_text(json.dumps(rev_rows, indent=1))
    if rev_paths:
        contact_sheet(rev_paths, rev_dir / "sheet.jpg")

    with open(OUT / "manifest.csv", "w", newline="") as fh:
        cw = csv.DictWriter(fh, fieldnames=list(w.rows[0].keys()))
        cw.writeheader()
        cw.writerows(w.rows)
    tab = Counter((r["split"], r["cls"]) for r in w.rows)
    for split in ("train", "val"):
        print(split, {c: tab[(split, c)] for c in CLASSES})
    print(f"Seattle review candidates: {len(rev_rows)} ({sum(1 for r in rev_rows if r['key'] in review)} reviewed)")


if __name__ == "__main__":
    main()
