"""Build data/processed/ped_v1 (or ped_v2 with --negatives, ped_v3 with --countdown):
pedestrian signals only, leak-free splits.

Classes (2-class default): 0 walk, 1 dont_walk (countdown counts as dont_walk).
Classes (--countdown):     0 walk, 1 dont_walk, 2 countdown (hand+digits or digits-only).

Sources:
  Roboflow auralvision + gb_glasses + uci_ped_signals (CC BY 4.0). These overlap
  heavily with each other and their published splits leak, so: pool them, group
  near-duplicate images (dHash 16x16 incl. mirrored; distance <= DUP_BITS, a cutoff
  chosen from the observed gap between 15 and 30 bits), and split whole groups
  80/10/10 into train / val / test_rf.
  NYC tlony (US street photos): an independent test set, test_nyc. pedunknown is dropped.
Dropped classes: crosswalk/Crosswalks (kept in raw for Phase 3), object, vehicle lights.
--negatives (ped_v2/v3): auralvision images with NO pedestrian-signal box are kept as background
  images (empty label file). They teach "no signal here" (the model fired 'walk' on road and
  stripes). They join the same dedup groups, so they are split leak-free into train/val/test_rf.
--countdown (ped_v3): relabels the real Roboflow countdown boxes to class 2 and synthesizes
  realistic 7-segment countdown variants (both hand+digits and digits-only) on train/val
  full-housing dont_walk boxes that have an empty half; test_rf stays 100% real.
--dedup-train: keep only 1 representative image per near-duplicate group in train
  (prefers real countdowns, labeled images, and uci_ped_signals > auralvision > gb_glasses);
  val and test_rf stay unchanged so metrics remain comparable across runs.
--coco: add visually verified COCO train2017 pedestrian signals and vehicle-light hard
  negatives (from data/raw/coco_tl/verified_ped.json) to train.
--seattle-c1: add verified Seattle Crossing 1 frames (data/seattle/crossing1_train/) to
  train (Crossing 2 and pixel_photos remain strictly held out).

Images are symlinked (synthetic images written as jpg); labels are written as YOLO txt.

Run:  conda activate cv && python src/tools/build_dataset.py [--negatives --countdown --dedup-train --coco --seattle-c1 --name ped_v4]
"""
import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = None  # set in main()
CLASSES = ["walk", "dont_walk"]
RF_MAP = {"Walk": 0, "Don-t Walk": 1}
NYC_MAP = {6: 0, 5: 1}  # pedgreen -> walk, pedred -> dont_walk
RF_SETS = ["auralvision", "gb_glasses", "uci_ped_signals"]
NEG_SETS = ["auralvision"]  # visually checked: its no-signal images are street/crosswalk scenes
DUP_BITS = 24
SPLIT = (0.8, 0.1, 0.1)
SEED = 0
IMG_EXT = {".jpg", ".jpeg", ".png"}

# Verified real countdown stems in Roboflow (hand + digits visible inside the box)
REAL_COUNTDOWN_STEMS = {
    "Photo-on-3-11-23-at-1-57-PM-2_JPG.rf.1d80437f093b903f78bd87fc4b539045",
    "Photo-on-3-11-23-at-1-57-PM-2_JPG.rf.fc508eae2c716073a5054585f416c867",
    "S10_png_jpg.rf.116f6b1254a9d4471f2010a07d919386",
    "S10_png_jpg.rf.58e289a555eb742b7eaa5488db5daecb",
    "S10_png_jpg.rf.656a9098dae61e0add23420280bea3de",
    "S11_jpg.rf.8bd0f855a53cf89d9cbd49d7418adbc8",
    "S11_jpg.rf.9aa8c5159d5c243162989dedb83777e8",
    "S11_jpg.rf.a610878177807014df7a1e6d9079a35f",
    "S3_png_jpg.rf.b6eff70473c136abe4ccc27e30bdcf44",
    "S65_png_jpg.rf.7b2e7a4c61387e46ebaf1640a2059424",
    "S65_png_jpg.rf.ed427534a1ba6faaa17ea58e3dbd2121",
    "S65_png_jpg.rf.f7a4c5e654713877e0a0796eb9401b27",
    "S7_jpg.rf.75ed8d870a80bea51ed08872a10be773",
    "S7_jpg.rf.e2f205f222fa571fda9e8e301e55c9b2",
    "S7_jpg.rf.e89323e6b74260aa21e22e919c230c1b",
    "S9_png_jpg.rf.0cc76451388cd77fc7ce99092e60a0d2",
    "S9_png_jpg.rf.bcd78c484dc9854dbd9534428d6a834f",
    "S9_png_jpg.rf.bfbaa46c341c144a0d9954eafd2ceed4",
    "Screenshot-2022-12-02-173542_png.rf.7e17d1c1fe6ccc096ff55388ec933c4b",
    "Screenshot-2022-12-02-173542_png.rf.c14be1d11d90a1a845b1fd898baf83a7",
    "Screenshot-2022-12-02-173542_png.rf.d89d4dabf61953c1eb08d942de51881d",
    "cop_gettingthere31_05-31-2010_R4INNL9_jpg.rf.412d74f3c9b8f3db9072ca28f1bd8e23",
    "IMG_1054_PNG_jpg.rf.92120ffafac5925044c603d321126878",
    "IMG_1054_PNG_jpg.rf.8364bc94b754f0ddb5e48fbec6dc1d02",
}

SEGMENTS = {
    "0": (1, 1, 1, 1, 1, 1, 0), "1": (0, 1, 1, 0, 0, 0, 0),
    "2": (1, 1, 0, 1, 1, 0, 1), "3": (1, 1, 1, 1, 0, 0, 1),
    "4": (0, 1, 1, 0, 0, 1, 1), "5": (1, 0, 1, 1, 0, 1, 1),
    "6": (1, 0, 1, 1, 1, 1, 1), "7": (1, 1, 1, 0, 0, 0, 0),
    "8": (1, 1, 1, 1, 1, 1, 1), "9": (1, 1, 1, 1, 0, 1, 1),
}


def to_box(v: list[float]) -> list[float]:
    if len(v) == 4:
        return v
    xs, ys = v[0::2], v[1::2]
    return [(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys)]


def dhash(gray: np.ndarray) -> np.ndarray:
    g = cv2.resize(gray, (17, 16), interpolation=cv2.INTER_AREA)
    return np.packbits((g[:, 1:] > g[:, :-1]).flatten())


def collect_roboflow(negatives: bool, countdown: bool = False) -> list[dict]:
    items = []
    for name in RF_SETS:
        ds = RAW / "roboflow" / name
        names = yaml.safe_load((ds / "data.yaml").read_text())["names"]
        for split in ("train", "valid", "test"):
            for img in sorted((ds / split / "images").iterdir()):
                if img.suffix.lower() not in IMG_EXT:
                    continue
                lf = ds / split / "labels" / (img.stem + ".txt")
                rows = [l.split() for l in lf.read_text().splitlines() if l.strip()] if lf.exists() else []
                boxes = [[RF_MAP[names[int(r[0])]], *to_box(list(map(float, r[1:])))]
                         for r in rows if names[int(r[0])] in RF_MAP]
                if countdown and img.stem in REAL_COUNTDOWN_STEMS:
                    boxes = [[2 if b[0] == 1 else b[0], *b[1:]] for b in boxes]
                if boxes or (negatives and name in NEG_SETS):
                    items.append({"img": img, "boxes": boxes, "src": name})
    return items


def _draw_7seg(mask: np.ndarray, ch: str, x0: int, y0: int, w: int, h: int, t: int) -> None:
    a, b, c, d, e, f, g = SEGMENTS[ch]
    xm, ym, x1, y1 = x0 + w // 2, y0 + h // 2, x0 + w, y0 + h
    if a: cv2.line(mask, (x0 + t, y0 + t // 2), (x1 - t, y0 + t // 2), 255, t)
    if b: cv2.line(mask, (x1 - t // 2, y0 + t), (x1 - t // 2, ym - t // 2), 255, t)
    if c: cv2.line(mask, (x1 - t // 2, ym + t // 2), (x1 - t // 2, y1 - t), 255, t)
    if d: cv2.line(mask, (x0 + t, y1 - t // 2), (x1 - t, y1 - t // 2), 255, t)
    if e: cv2.line(mask, (x0 + t // 2, ym + t // 2), (x0 + t // 2, y1 - t), 255, t)
    if f: cv2.line(mask, (x0 + t // 2, y0 + t), (x0 + t // 2, ym - t // 2), 255, t)
    if g: cv2.line(mask, (x0 + t, ym), (x1 - t, ym), 255, t)


def _synth_countdown_on_image(im: np.ndarray, boxes: list[list[float]], rng: random.Random,
                              np_rng: np.random.Generator) -> tuple[np.ndarray, list[list[float]]] | None:
    """If im has any full-housing dont_walk box with a dark half, synthesize countdown digits."""
    H, W = im.shape[:2]
    out_im = im.copy()
    new_boxes = [list(b) for b in boxes]
    changed = False
    for idx, (c, cx, cy, bw, bh) in enumerate(boxes):
        if c != 1 or not (0.80 <= bw / max(bh, 1e-6) <= 1.35):
            continue
        x0, y0 = max(0, int((cx - bw / 2) * W)), max(0, int((cy - bh / 2) * H))
        x1, y1 = min(W, int((cx + bw / 2) * W)), min(H, int((cy + bh / 2) * H))
        crop = out_im[y0:y1, x0:x1]
        ch, cw = crop.shape[:2]
        if ch < 28 or cw < 28:
            continue
        b_ch, _, r_ch = crop[:, :, 0].astype(int), crop[:, :, 1].astype(int), crop[:, :, 2].astype(int)
        hot = (r_ch > 125) & ((r_ch - b_ch) > 45)
        mid = cw // 2
        lf, rf = hot[:, :mid].mean(), hot[:, mid:].mean()
        if lf > 0.035 and rf < 0.015:
            hand_left = True
        elif rf > 0.035 and lf < 0.015:
            hand_left = False
        else:
            continue

        med_col = np.median(crop[hot], axis=0).astype(np.float32) if hot.sum() > 10 else np.array([20.0, 110.0, 255.0])
        if rng.random() < 0.35:
            # Erase only the dilated orange hand pixels (no rectangular patch seam)
            half_mask = np.zeros((ch, cw), dtype=np.uint8)
            if hand_left:
                half_mask[:, :mid] = hot[:, :mid].astype(np.uint8) * 255
            else:
                half_mask[:, mid:] = hot[:, mid:].astype(np.uint8) * 255
            dil = cv2.dilate(half_mask, np.ones((5, 5), np.uint8), iterations=2)
            dark = crop[~hot]
            bg_val = np.median(dark, axis=0) if len(dark) > 10 else np.array([25.0, 25.0, 25.0])
            noise = np_rng.normal(0.0, 5.0, crop.shape)
            filled = np.clip(bg_val[None, None, :] + noise, 0, 255).astype(np.float32)
            alpha = cv2.GaussianBlur(dil.astype(np.float32) / 255.0, (5, 5), 1.0)[:, :, None]
            crop[:] = np.clip(crop.astype(np.float32) * (1.0 - alpha) + filled * alpha, 0, 255).astype(np.uint8)

        num = str(rng.randint(1, 25))
        rx0, rx1 = (int(0.55 * cw), int(0.89 * cw)) if hand_left else (int(0.11 * cw), int(0.45 * cw))
        ry0, ry1 = int(0.22 * ch), int(0.78 * ch)
        rw, rh = max(6, rx1 - rx0), max(10, ry1 - ry0)
        mask = np.zeros((ch, cw), dtype=np.uint8)
        t = max(1, int(round(min(rw, rh) * 0.11)))
        if len(num) == 1:
            dw = int(rw * 0.56)
            _draw_7seg(mask, num, rx0 + (rw - dw) // 2, ry0, dw, rh, t)
        else:
            gap = max(2, int(rw * 0.12))
            dw = max(4, (rw - gap) // 2)
            _draw_7seg(mask, num[0], rx0, ry0, dw, rh, t)
            _draw_7seg(mask, num[1], rx0 + dw + gap, ry0, dw, rh, t)

        if rng.random() < 0.6 and min(cw, ch) >= 48:
            step = max(3, min(cw, ch) // 28)
            grid_m = np.zeros_like(mask, dtype=np.float32)
            grid_m[::step, ::step] = 1.0
            grid_m = cv2.GaussianBlur(grid_m, (0, 0), max(0.5, step * 0.3))
            grid_m /= max(grid_m.max(), 1e-6)
            core = (mask.astype(np.float32) / 255.0) * (0.45 + 0.55 * grid_m)
        else:
            core = mask.astype(np.float32) / 255.0

        halo = cv2.GaussianBlur(core, (0, 0), max(1.0, ch * 0.04))
        out_f = crop.astype(np.float32)
        out_f += core[:, :, None] * med_col[None, None, :] * 1.15
        out_f += halo[:, :, None] * np.array([0.0, 90.0, 255.0], dtype=np.float32) * 0.45
        crop[:] = np.clip(out_f, 0, 255).astype(np.uint8)
        new_boxes[idx][0] = 2
        changed = True
    return (out_im, new_boxes) if changed else None


def group_duplicates(items: list[dict]) -> list[int]:
    gray = [cv2.imread(str(it["img"]), cv2.IMREAD_GRAYSCALE) for it in items]
    h = np.array([dhash(g) for g in gray])
    hf = np.array([dhash(g[:, ::-1]) for g in gray])
    parent = list(range(len(items)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for s in range(0, len(h), 256):
        a = h[s:s + 256]
        d = np.minimum(np.unpackbits(np.bitwise_xor(a[:, None], h[None]), axis=2).sum(2),
                       np.unpackbits(np.bitwise_xor(a[:, None], hf[None]), axis=2).sum(2))
        for i, j in zip(*np.nonzero(d <= DUP_BITS)):
            ri, rj = find(s + i), find(j)
            if ri != rj:
                parent[ri] = rj
    return [find(i) for i in range(len(items))]


def collect_nyc() -> list[dict]:
    d = RAW / "nyc_tlony" / "tlony" / "data"
    items = []
    for lf in sorted((d / "labels" / "train").glob("*.txt")):
        rows = [l.split() for l in lf.read_text().splitlines() if l.strip()]
        boxes = [[NYC_MAP[int(r[0])], *map(float, r[1:5])] for r in rows if int(r[0]) in NYC_MAP]
        if boxes:
            items.append({"img": d / "images" / "train" / (lf.stem + ".jpg"), "boxes": boxes, "src": "nyc"})
    return items


def _write_labels(path: Path, boxes: list[list[float]], cnt: Counter) -> None:
    lines = []
    for c, x, y, w, h in boxes:
        x, y = min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)
        lines.append(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
        cnt[CLASSES[c]] += 1
    path.write_text("".join(l + "\n" for l in lines))


def collect_coco() -> list[dict]:
    vpath = RAW / "coco_tl" / "verified_ped.json"
    data = json.loads(vpath.read_text())
    img_dir = RAW / "coco_tl" / "images" / "train2017"
    items = []
    for stem, boxes in data["boxes_by_stem"].items():
        p = img_dir / f"{stem}.jpg"
        if p.exists():
            items.append({"img": p, "boxes": boxes, "src": "coco", "no_synth": True})
    for stem in data["hard_neg_stems"]:
        p = img_dir / f"{stem}.jpg"
        if p.exists():
            items.append({"img": p, "boxes": [], "src": "coco", "no_synth": True})
    return items


def collect_seattle_c1() -> list[dict]:
    d = ROOT / "data" / "seattle" / "crossing1_train"
    items = []
    for img in sorted((d / "images").glob("*.jpg")):
        lf = d / "labels" / f"{img.stem}.txt"
        rows = [l.split() for l in lf.read_text().splitlines() if l.strip()] if lf.exists() else []
        boxes = [[int(r[0]), *map(float, r[1:5])] for r in rows]
        if boxes:
            items.append({"img": img, "boxes": boxes, "src": "seattle_c1", "no_synth": True})
    return items


def write(split: str, items: list[dict], synth_variants: int = 0) -> Counter:
    (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
    cnt = Counter()
    rng = random.Random(SEED)
    np_rng = np.random.default_rng(SEED)
    synth_imgs = 0
    for it in items:
        stem = f"{it['src']}__{it['img'].stem}"
        (OUT / "images" / split / f"{stem}{it['img'].suffix.lower()}").symlink_to(it["img"].resolve())
        _write_labels(OUT / "labels" / split / f"{stem}.txt", it["boxes"], cnt)
        if synth_variants > 0 and not it.get("no_synth") and any(b[0] == 1 for b in it["boxes"]):
            im = cv2.imread(str(it["img"]))
            if im is not None:
                for v in range(synth_variants):
                    res = _synth_countdown_on_image(im, it["boxes"], rng, np_rng)
                    if res is None:
                        break
                    sim, sboxes = res
                    s_stem = f"{stem}__synth_cd{v}"
                    cv2.imwrite(str(OUT / "images" / split / f"{s_stem}.jpg"), sim, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                    _write_labels(OUT / "labels" / split / f"{s_stem}.txt", sboxes, cnt)
                    synth_imgs += 1
    if synth_imgs:
        print(f"    + synthesized {synth_imgs} countdown images in {split}")
    return cnt


def _pick_representative(group: list[dict]) -> dict:
    """Choose the cleanest representative from a near-duplicate group for --dedup-train."""
    src_rank = {"uci_ped_signals": 0, "auralvision": 1, "gb_glasses": 2}
    return min(
        group,
        key=lambda it: (
            0 if any(b[0] == 2 for b in it["boxes"]) else 1,
            0 if it["boxes"] else 1,
            src_rank.get(it["src"], 9),
            -len(it["boxes"]),
            it["img"].stem,
        ),
    )


def main() -> None:
    global OUT, CLASSES
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="ped_v1")
    ap.add_argument("--negatives", action="store_true", help="keep signal-free auralvision images")
    ap.add_argument("--countdown", action="store_true", help="3 classes: add countdown (real + synthetic)")
    ap.add_argument("--dedup-train", action="store_true", help="keep 1 representative per dHash group in train")
    ap.add_argument("--coco", action="store_true", help="add mined COCO street ped signals + vehicle hard negatives to train")
    ap.add_argument("--seattle-c1", action="store_true", help="add verified Seattle Crossing 1 frames to train")
    a = ap.parse_args()
    if a.countdown:
        CLASSES = ["walk", "dont_walk", "countdown"]
    OUT = ROOT / "data" / "processed" / a.name
    if OUT.exists():
        shutil.rmtree(OUT)
    rf = collect_roboflow(a.negatives, a.countdown)
    roots = group_duplicates(rf)
    groups = defaultdict(list)
    for it, r in zip(rf, roots):
        groups[r].append(it)
    keys = sorted(groups)
    random.Random(SEED).shuffle(keys)
    n = len(keys)
    cut1, cut2 = int(n * SPLIT[0]), int(n * (SPLIT[0] + SPLIT[1]))
    splits = {"train": keys[:cut1], "val": keys[cut1:cut2], "test_rf": keys[cut2:]}
    print(f"Roboflow pool: {len(rf)} images ({sum(not it['boxes'] for it in rf)} background) -> {n} near-duplicate groups "
          f"(largest {max(len(g) for g in groups.values())})")
    for s, ks in splits.items():
        if a.dedup_train and s == "train":
            its = [_pick_representative(groups[k]) for k in ks]
        else:
            its = [it for k in ks for it in groups[k]]
        if s == "train":
            if a.coco:
                its += collect_coco()
            if a.seattle_c1:
                its += collect_seattle_c1()
        sv = 2 if (a.countdown and s == "train") else (1 if (a.countdown and s == "val") else 0)
        c = write(s, its, synth_variants=sv)
        print(f"  {s:<8} groups {len(ks):>5}  images {len(its):>5}  "
              f"background {sum(not it['boxes'] for it in its):>5}  boxes {dict(c)}  "
              f"by source {dict(Counter(it['src'] for it in its))}")
    nyc = collect_nyc()
    c = write("test_nyc", nyc)
    print(f"  test_nyc images {len(nyc):>5}  boxes {dict(c)}")
    cfg = {"path": str(OUT), "train": "images/train", "val": "images/val",
           "test": "images/test_nyc", "names": {i: n for i, n in enumerate(CLASSES)}}
    (ROOT / "configs" / f"{a.name}.yaml").write_text(
        "# Built by src/tools/build_dataset.py. Extra test split: images/test_rf (Roboflow, leak-free).\n"
        + yaml.safe_dump(cfg, sort_keys=False))
    print(f"wrote configs/{a.name}.yaml")


if __name__ == "__main__":
    main()
