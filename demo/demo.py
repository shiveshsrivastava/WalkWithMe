"""WalkWithMe demo: run the full pipeline on the 7 sample frames in demo/samples/.

    python demo/demo.py

Downloads the three checkpoints into checkpoints/ if they are missing, then writes
    results/demo/<name>_pred.jpg   frame with segmentation overlay (green sidewalk, cyan crosswalk),
                                   classified signal boxes and the frame's state
    results/demo/predictions.json  state, crosswalk shares and every box per frame
and prints each frame's state next to the expected one.

The samples are 4K frames from the held-out crossing of the Seattle test walk (crossing 2): walking
on the sidewalk, approaching the corner, waiting at "don't walk", crossing on "walk", and the
countdown. Single frames are classified without the temporal filter; src/main.py on a video adds it.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from main import Pipeline, run_images  # noqa: E402
from utils import ensure_weights, list_images  # noqa: E402

EXPECTED = {  # sample name -> (expected state, expected curb gate)
    "01_sidewalk": ("none", False),
    "02_approach": ("none", False),
    "03_dont_walk": ("dont_walk", True),
    "04_dont_walk_near": ("dont_walk", True),
    "05_walk": ("walk", True),
    "06_walk_crossing": ("walk", True),
    "07_countdown": ("countdown", True),
}


def main() -> None:
    samples = list_images(ROOT / "demo" / "samples")
    out = ROOT / "results" / "demo"
    out.mkdir(parents=True, exist_ok=True)
    pipe = Pipeline(ensure_weights())
    results = run_images(pipe, samples, out)

    print(f"\n{'frame':22s} {'predicted':12s} {'expected':12s} at crosswalk")
    n_ok = 0
    for r in results:
        name = Path(r["image"]).stem
        exp_state, exp_gate = EXPECTED.get(name, ("?", None))
        ok = r["state"] == exp_state and r["at_crosswalk"] == exp_gate
        n_ok += ok
        print(f"{name:22s} {r['state']:12s} {exp_state:12s} {str(r['at_crosswalk']):5s}  {'ok' if ok else 'MISMATCH'}")
    print(f"\n{n_ok}/{len(results)} frames as expected. Outputs in {out}")


if __name__ == "__main__":
    main()
