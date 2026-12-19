"""Download the sidewalk/crosswalk subset of SANPO-Real (human-annotated frames only).

SANPO (Google Research, CC BY 4.0): https://github.com/google-research-datasets/sanpo_dataset
Public bucket gs://gresearch/sanpo_dataset/v0, read over plain HTTPS (no gcloud needed).

Selection (per session, per camera, left lens only):
  - frame is HUMAN_ANNOTATED (frame_segmentation_annotation_type.json), and
  - sidewalk (id 3) or crosswalk (id 5) covers >= --min-frac of the mask.

Frames are downscaled on arrival to keep disk use small (full set is ~6 TB, 2208x1242 PNG):
  images/<split>/<session>__<camera>__<frame>.jpg   RGB, long side --long-side, JPEG q95
  masks/<split>/<same stem>.png                     uint8 SANPO semantic id (0..30), nearest resize
manifest.csv lists every kept frame with its sidewalk / crosswalk pixel fractions.
Resumable: frames already on disk are skipped.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = "https://storage.googleapis.com/gresearch/sanpo_dataset/v0"
REAL = f"{BASE}/sanpo-real"
CAMERAS = ("camera_chest", "camera_head")
SIDEWALK, CROSSWALK = 3, 5


def fetch(url: str, retries: int = 4) -> bytes | None:
    """GET a URL; None on 404, retry on transient errors."""
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if attempt == retries - 1:
                raise
        except Exception:
            if attempt == retries - 1:
                raise
        time.sleep(2 * (attempt + 1))
    return None


def resize_pair(img: np.ndarray, sem: np.ndarray, long_side: int) -> tuple[np.ndarray, np.ndarray]:
    h, w = sem.shape
    s = long_side / max(h, w)
    if s >= 1.0:
        return img, sem
    size = (round(w * s), round(h * s))
    return (cv2.resize(img, size, interpolation=cv2.INTER_AREA),
            cv2.resize(sem, size, interpolation=cv2.INTER_NEAREST))


def process_frame(job: tuple[str, str, str, int], out: Path, min_frac: float, long_side: int) -> dict | None:
    split, sid, cam, f = job
    stem = f"{sid}__{cam}__{f:06d}"
    img_p = out / "images" / split / f"{stem}.jpg"
    mask_p = out / "masks" / split / f"{stem}.png"

    if img_p.exists() and mask_p.exists():
        sem = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE)
    else:
        mb = fetch(f"{REAL}/{sid}/{cam}/left/segmentation_masks/{f:06d}.png")
        if mb is None:
            return None
        # SANPO mask PNG: R = semantic id, B = instance id (OpenCV BGR order -> channel 2).
        sem = cv2.imdecode(np.frombuffer(mb, np.uint8), cv2.IMREAD_UNCHANGED)[..., 2].copy()
    sw = float((sem == SIDEWALK).mean())
    cw = float((sem == CROSSWALK).mean())
    if sw < min_frac and cw < min_frac:
        return None

    if not (img_p.exists() and mask_p.exists()):
        ib = fetch(f"{REAL}/{sid}/{cam}/left/video_frames/{f:06d}.png")
        if ib is None:
            return None
        img = cv2.imdecode(np.frombuffer(ib, np.uint8), cv2.IMREAD_COLOR)
        if img.shape[:2] != sem.shape:
            raise ValueError(f"{stem}: image {img.shape[:2]} vs mask {sem.shape}")
        img, sem = resize_pair(img, sem, long_side)
        img_p.parent.mkdir(parents=True, exist_ok=True)
        mask_p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(mask_p), sem)
        cv2.imwrite(str(img_p), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return {"split": split, "session": sid, "camera": cam, "frame": f, "stem": stem,
            "sidewalk_frac": round(sw, 5), "crosswalk_frac": round(cw, 5)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "raw" / "sanpo")
    ap.add_argument("--splits", nargs="+", default=["test", "train"])
    ap.add_argument("--cameras", nargs="+", default=list(CAMERAS))
    ap.add_argument("--min-frac", type=float, default=0.005)
    ap.add_argument("--long-side", type=int, default=1280)
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    out: Path = args.out
    (out / "meta" / "sessions").mkdir(parents=True, exist_ok=True)
    for name in ("labelmap.json", "labeltype.json"):
        (out / "meta" / name).write_bytes(fetch(f"{BASE}/{name}"))

    jobs: list[tuple[str, str, str, int]] = []
    for split in args.splits:
        ids_txt = fetch(f"{REAL}/splits/{split}_session_ids.txt").decode()
        (out / "meta" / f"{split}_session_ids.txt").write_text(ids_txt)
        ids = [s.strip() for s in ids_txt.splitlines() if s.strip()]

        def session_jobs(sid: str) -> list[tuple[str, str, str, int]]:
            found = []
            for cam in args.cameras:
                b = fetch(f"{REAL}/{sid}/{cam}/left/frame_segmentation_annotation_type.json")
                if b is None:
                    continue
                d = fetch(f"{REAL}/{sid}/description.json")
                if d is not None:
                    (out / "meta" / "sessions" / f"{sid}.json").write_bytes(d)
                types = json.loads(b)
                found += [(split, sid, cam, int(k)) for k, v in types.items() if v == "HUMAN_ANNOTATED"]
            return found

        with ThreadPoolExecutor(args.workers) as ex:
            for js in ex.map(session_jobs, ids):
                jobs += js
        print(f"[{split}] {len(ids)} sessions, human-annotated frames to check: "
              f"{sum(1 for j in jobs if j[0] == split)}", flush=True)

    rows: list[dict] = []
    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        futs = ex.map(lambda j: process_frame(j, out, args.min_frac, args.long_side), jobs)
        for i, r in enumerate(futs, 1):
            if r is not None:
                rows.append(r)
            if i % 500 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} checked, {len(rows)} kept, {time.time() - t0:.0f}s", flush=True)

    rows.sort(key=lambda r: (r["split"], r["session"], r["camera"], r["frame"]))
    with open(out / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for split in args.splits:
        rs = [r for r in rows if r["split"] == split]
        print(f"[{split}] kept {len(rs)} frames from {len({r['session'] for r in rs})} sessions")


if __name__ == "__main__":
    main()
