"""Download the 4,139 COCO train2017 images listed in data/raw/coco_tl/tl_train2017.txt.

Resumable: skips existing non-empty JPEGs. Never touches existing labels.

Run:  conda activate cv && python src/tools/download_coco_tl.py
"""
import concurrent.futures
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COCO_TL = ROOT / "data" / "raw" / "coco_tl"
LIST_FILE = COCO_TL / "tl_train2017.txt"
OUT_DIR = COCO_TL / "images" / "train2017"


def fetch_one(stem: str) -> tuple[str, bool, str]:
    dst = OUT_DIR / f"{stem}.jpg"
    if dst.exists() and dst.stat().st_size > 1000:
        return stem, True, "cached"
    url = f"http://images.cocodataset.org/train2017/{stem}.jpg"
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            data = r.read()
        if len(data) < 1000:
            return stem, False, f"tiny ({len(data)} B)"
        tmp = dst.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(dst)
        return stem, True, "ok"
    except Exception as e:  # noqa: BLE001
        return stem, False, str(e)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stems = [Path(l.strip()).stem for l in LIST_FILE.read_text().splitlines() if l.strip()]
    print(f"Downloading {len(stems)} COCO train2017 images -> {OUT_DIR.relative_to(ROOT)}")
    ok_cnt, cached_cnt, errs = 0, 0, []
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for i, (stem, ok, msg) in enumerate(ex.map(fetch_one, stems), 1):
            if ok:
                ok_cnt += 1
                if msg == "cached":
                    cached_cnt += 1
            else:
                errs.append((stem, msg))
            if i % 500 == 0 or i == len(stems):
                print(f"  {i}/{len(stems)}  ok={ok_cnt} (cached={cached_cnt})  err={len(errs)}", flush=True)
    if errs:
        print(f"Sample errors: {errs[:5]}")


if __name__ == "__main__":
    main()
