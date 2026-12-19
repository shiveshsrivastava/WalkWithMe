"""Prepare verified real street-scene sources for ped_v4:
1. Saves visually verified COCO train2017 pedestrian signal boxes + hard-negative
   vehicle-light stems to data/raw/coco_tl/verified_ped.json.
2. Extracts ~50 frames from Seattle Crossing 1 (t=218..247.2s in seattle_3min_145_325.mp4)
   into data/seattle/crossing1_train/, leaving Crossing 2 (t=282..325s) and all
   pixel_photos strictly held out for testing.

Run:  conda activate cv && python src/tools/prepare_ped_v4_sources.py
"""
import json
import os
from collections import Counter
from pathlib import Path

os.environ["YOLO_AUTOINSTALL"] = "False"

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
COCO_TL = ROOT / "data" / "raw" / "coco_tl"
CLIP = ROOT / "data" / "seattle" / "seattle_3min_145_325.mp4"
OUT_SEATTLE = ROOT / "data" / "seattle" / "crossing1_train"
WEIGHTS = ROOT / "runs" / "train" / "ped_v3_y26n_960_b8" / "weights" / "best.pt"

# Visually verified ranks from runs/audit/coco_mine/{walk,dont_walk,countdown}_p{0..3}.jpg
VERIFIED_WALK_RANKS = [1, 2, 6, 10, 12, 18, 25, 34, 48, 50, 73, 79, 127, 156, 207, 212, 216, 248, 303, 307, 325]
VERIFIED_DONT_RANKS = [
    0, 9, 16, 24, 26, 28, 37, 38, 43, 48, 52, 53, 54, 63, 70, 71, 75, 90, 92, 93,
    99, 119, 135, 138, 143, 147, 153, 155, 164, 175, 177,
    197, 210, 216, 217, 224, 225, 265, 275, 276, 283,
]
VERIFIED_DONT_TO_CD = [199]  # digits-only '0' inside dont_walk_p2

VERIFIED_CD_TO_WALK = [67, 216, 245]
VERIFIED_CD_TO_DONT = [
    4, 8, 16, 19, 20, 28, 37, 38, 54, 65,
    96, 98, 100, 109, 113, 114, 118, 122, 126, 132, 135, 136, 156, 160, 170, 178, 182, 191,
    197, 204, 210, 217, 223, 250, 262,
]
VERIFIED_CD_RANKS = [15, 89, 140, 212, 233, 280]


def prepare_coco() -> None:
    mined = json.loads((COCO_TL / "mined_candidates.json").read_text())
    cands = mined["candidates"]
    by_stem: dict[str, list[list[float]]] = {}

    def add(src_cls: str, ranks: list[int], out_cls: int) -> None:
        arr = cands[src_cls]
        for r in ranks:
            it = arr[r]
            by_stem.setdefault(it["stem"], []).append([out_cls, *it["box"]])

    add("walk", VERIFIED_WALK_RANKS, 0)
    add("dont_walk", VERIFIED_DONT_RANKS, 1)
    add("dont_walk", VERIFIED_DONT_TO_CD, 2)
    add("countdown", VERIFIED_CD_TO_WALK, 0)
    add("countdown", VERIFIED_CD_TO_DONT, 1)
    add("countdown", VERIFIED_CD_RANKS, 2)

    # Exclude any image that had positive boxes from hard_neg_stems
    hard_negs = [s for s in mined["hard_neg_stems"] if s not in by_stem]
    cnt = Counter(b[0] for bs in by_stem.values() for b in bs)
    out = {
        "pos_images": len(by_stem),
        "box_counts": {"walk": cnt[0], "dont_walk": cnt[1], "countdown": cnt[2]},
        "hard_neg_images": len(hard_negs),
        "boxes_by_stem": by_stem,
        "hard_neg_stems": hard_negs,
    }
    dest = COCO_TL / "verified_ped.json"
    dest.write_text(json.dumps(out, indent=1))
    print(f"Wrote {dest.relative_to(ROOT)}: pos_images={len(by_stem)} boxes={out['box_counts']} hard_negs={len(hard_negs)}")


def prepare_seattle_crossing1() -> None:
    if OUT_SEATTLE.exists():
        for p in OUT_SEATTLE.rglob("*"):
            if p.is_file():
                p.unlink()
    (OUT_SEATTLE / "images").mkdir(parents=True, exist_ok=True)
    (OUT_SEATTLE / "labels").mkdir(parents=True, exist_ok=True)

    # Sample Crossing 1 across all three phases (t=219..247.2s):
    # - dont_walk approach: 219..236s every 1.2s (15 frames)
    # - walk phase: 237.0..239.2s & 241.5..243.6s every 0.25s (19 frames)
    # - countdown phase (hand+digits & digits-only blink): 243.9..247.1s every 0.20s (17 frames)
    times = (
        [round(219.0 + i * 1.2, 2) for i in range(15)]
        + [round(237.0 + i * 0.25, 2) for i in range(10)]
        + [round(241.5 + i * 0.25, 2) for i in range(9)]
        + [round(243.9 + i * 0.20, 2) for i in range(17)]
    )

    m = YOLO(str(WEIGHTS))
    cap = cv2.VideoCapture(str(CLIP))
    assert cap.isOpened(), f"Cannot open {CLIP}"

    qa_tiles = []
    cnt = Counter()
    saved = 0
    for sec in times:
        idx = int(round((sec - 145.0) * 30.0))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        if frame.shape[1] > frame.shape[0]:
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        H, W = frame.shape[:2]

        r = m.predict(frame, imgsz=1280, conf=0.20, agnostic_nms=True, verbose=False)[0]
        if len(r.boxes) == 0:
            continue
        # Keep top detection (Crossing 1 has 1 main signal in frame)
        ci = int(r.boxes.cls[0])
        sf = float(r.boxes.conf[0])
        x0, y0, x1, y1 = [float(v) for v in r.boxes.xyxy[0].cpu().numpy()]

        # Ground-truth phase override from our verified video timeline:
        # 219..236s is steady dont_walk (1); 237..243.6s is walk (0); >=243.8s is countdown (2)
        if sec <= 236.5:
            ci = 1
        elif sec <= 243.7:
            ci = 0
        else:
            ci = 2

        cx, cy = (x0 + x1) / (2 * W), (y0 + y1) / (2 * H)
        bw, bh = (x1 - x0) / W, (y1 - y0) / H
        if bw > 0.3 or bh > 0.3:  # reject any glitch box
            continue

        stem = f"crossing1_t{int(round(sec * 100)):05d}"
        cv2.imwrite(str(OUT_SEATTLE / "images" / f"{stem}.jpg"), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        (OUT_SEATTLE / "labels" / f"{stem}.txt").write_text(f"{ci} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
        cnt[ci] += 1
        saved += 1

        # Zoomed QA crop around the labeled box
        px0, py0 = max(0, int(x0 - 40)), max(0, int(y0 - 40))
        px1, py1 = min(W, int(x1 + 40)), min(H, int(y1 + 40))
        vis = frame.copy()
        col = (0, 220, 0) if ci == 0 else ((0, 120, 255) if ci == 1 else (255, 200, 0))
        cv2.rectangle(vis, (int(x0), int(y0)), (int(x1), int(y1)), col, 3)
        tile = cv2.resize(vis[py0:py1, px0:px1], (96, 96))
        cv2.putText(tile, f"{sec:.1f} c{ci}", (2, 13), 0, 0.38, (0, 255, 255), 1)
        qa_tiles.append(tile)

    cap.release()
    if qa_tiles:
        qa_tiles += [np.zeros((96, 96, 3), np.uint8)] * (-len(qa_tiles) % 10)
        grid = np.vstack([np.hstack(qa_tiles[i:i + 10]) for i in range(0, len(qa_tiles), 10)])
        qa_path = ROOT / "runs" / "audit" / "seattle_crossing1_qa.jpg"
        qa_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(qa_path), grid)
        print(f"Wrote {saved} Crossing 1 frames ({dict(cnt)}) and {qa_path.relative_to(ROOT)}")


if __name__ == "__main__":
    prepare_coco()
    prepare_seattle_crossing1()
