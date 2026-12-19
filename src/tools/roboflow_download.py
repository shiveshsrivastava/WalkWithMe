"""Download selected Roboflow Universe datasets (YOLO txt format) via plain HTTP.

Each dataset is extracted into its own folder under data/raw/roboflow/<name>/.
The API key comes from .env and is never printed.

Run:  conda activate cv && python src/tools/roboflow_download.py
"""
import io
import json
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "data" / "raw" / "roboflow"

# (local name, workspace/project, version, export format); versions from src/tools/roboflow_survey.py
DATASETS = [
    ("auralvision", "merlimar-zt8am/auralvision", 3, "yolov8"),
    ("gb_glasses", "gbglasses/gb_glasses", 1, "yolov8"),
    ("uci_ped_signals", "uci-senior-project/pedestrian-signals", 10, "yolov5pytorch"),
    ("keirishan_path_signal", "keirishan-balachandran/pedestrian-path-signal-detection", 4, "yolov8"),
]


def load_key() -> str:
    for line in (ROOT / ".env").read_text().splitlines():
        if line.strip().startswith("ROBOFLOW_API_KEY="):
            return line.split("=", 1)[1].strip().strip("'\"")
    raise SystemExit("ROBOFLOW_API_KEY not found in .env")


def export_link(slug: str, version: int, fmt: str, key: str) -> str:
    url = f"https://api.roboflow.com/{slug}/{version}/{fmt}?api_key={key}"
    for _ in range(30):  # the export may need to be generated first
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                d = json.load(r)
        except Exception as e:  # noqa: BLE001
            raise SystemExit(f"{slug}: {str(e).replace(key, '***')}") from None
        link = d.get("export", {}).get("link")
        if link:
            return link
        time.sleep(5)
    raise SystemExit(f"{slug}: export link not ready")


def main() -> None:
    key = load_key()
    for name, slug, version, fmt in DATASETS:
        out = DEST / name
        if out.exists() and any(out.iterdir()):
            print(f"{name}: already present, skipping")
            continue
        out.mkdir(parents=True, exist_ok=True)
        link = export_link(slug, version, fmt, key)
        with urllib.request.urlopen(link, timeout=1800) as r:
            data = r.read()
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for m in z.namelist():  # refuse path traversal
                if m.startswith("/") or ".." in Path(m).parts:
                    raise SystemExit(f"{name}: unsafe path in zip: {m}")
            z.extractall(out)
        (out / "SOURCE.txt").write_text(
            f"https://universe.roboflow.com/{slug}\nversion {version}, export {fmt}, license CC BY 4.0\n")
        print(f"{name}: {len(data) / 1e6:.0f} MB -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
