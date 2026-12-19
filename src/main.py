"""WalkWithMe: pedestrian signal state from a phone camera, on images or a video.

Pipeline (see the report, Figure 1):
  1. segmentation (LR-ASPP MobileNetV3-Small) -> crosswalk share of the ground ahead -> curb gate
  2. detector (YOLO26n, conf 0.05)            -> up to 4 signal proposals, class ignored
  3. state classifier (MobileNetV3-Small)     -> walk / dont_walk / countdown / unlit_or_back / not_signal per box
  4. video only: temporal state machine (K-of-M) -> a cue is spoken when the confirmed state changes
     while the curb gate is open

Images:  python src/main.py --input demo/samples --out results/demo
         -> one annotated JPEG per image + predictions.json (per-frame state, no temporal filter)
Video:   python src/main.py --input clip.mp4 --out results/clip --render
         -> cues.json (spoken cues with times) and, with --render, an annotated MP4

Missing weights are downloaded from the GitHub release into checkpoints/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "False")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2

import config
from model import Segmenter, SignalDetector, StateClassifier
from temporal.state_machine import SignalStateMachine, TemporalConfig
from utils import Hysteresis, draw_result, ensure_weights, list_images, region_fractions, to_portrait

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv"}


class Pipeline:
    def __init__(self, weights: dict[str, Path]) -> None:
        self.det = SignalDetector(weights["detector"])
        self.clf = StateClassifier(weights["classifier"])
        self.seg = Segmenter(weights["segmentation"])

    def signals(self, bgr, props) -> list[dict]:
        """Classify proposals; one dict per box with its most likely state and probability."""
        probs = self.clf(bgr, [b for b, _ in props])
        out = []
        for (box, dconf), pr in zip(props, probs):
            k = int(pr.argmax())
            out.append({"state": self.clf.classes[k], "prob": round(float(pr[k]), 4),
                        "xyxy": [round(v, 1) for v in box], "det_conf": round(dconf, 4)})
        return out

    def ground(self, bgr) -> tuple:
        cls_map = self.seg(bgr)
        return cls_map, region_fractions(cls_map, self.seg.classes)


def frame_state(signals: list[dict]) -> str:
    """Single-frame decision with the same floors and conflict rule as the state machine, but no history."""
    kept = [s for s in signals if s["state"] in config.SPOKEN_STATES and s["prob"] >= config.STATE_FLOORS[s["state"]]]
    if not kept:
        return "none"
    if any(s["state"] != "walk" for s in kept):  # any confident stop blocks walk
        kept = [s for s in kept if s["state"] != "walk"]
    return max(kept, key=lambda s: s["prob"])["state"]


def curb_raw(fr: dict) -> bool:
    g = config.CURB_GATE
    return fr["ahead"] >= g["theta_ahead"] or fr["near"] >= g["theta_near"]


# ---------------------------------------------------------------------------------------- images
def run_images(pipe: Pipeline, paths: list[Path], out_dir: Path) -> list[dict]:
    results = []
    for p in paths:
        bgr = cv2.imread(str(p))
        if bgr is None:
            print(f"skip {p}: not an image")
            continue
        t0 = time.time()
        cls_map, fr = pipe.ground(bgr)
        sig = pipe.signals(bgr, pipe.det(bgr))
        state = frame_state(sig)
        at_curb = curb_raw(fr)
        ms = (time.time() - t0) * 1000
        rec = {"image": p.name, "state": state, "at_crosswalk": at_curb,
               "crosswalk_share": {k: round(v, 3) for k, v in fr.items()}, "signals": sig, "ms": round(ms, 1)}
        results.append(rec)
        banner = f"{state.upper().replace('_', ' ')}   |   {'at crosswalk' if at_curb else 'not at crosswalk'}"
        cv2.imwrite(str(out_dir / f"{p.stem}_pred.jpg"), draw_result(bgr, cls_map, pipe.seg.classes, sig, banner),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"{p.name:28s} state={state:10s} at_crosswalk={str(at_curb):5s} "
              f"boxes={len(sig)} ({ms:.0f} ms)")
    (out_dir / "predictions.json").write_text(json.dumps(results, indent=2))
    return results


# ---------------------------------------------------------------------------------------- video
def run_video(pipe: Pipeline, path: Path, out_dir: Path, render: bool) -> list[dict]:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cfg = TemporalConfig.from_yaml(config.TEMPORAL_CONFIG)
    sm = SignalStateMachine(cfg, fps=fps)
    cg, dg = config.CURB_GATE, config.DETECT_GATE
    curb = Hysteresis(cg["open_k"], cg["open_m"], cg["close_sec"])
    detect = Hysteresis(dg["open_k"], dg["open_m"], dg["hold_sec"])
    writer, cues = None, []
    cls_map, is_open, active, was_open, was_active = None, False, False, False, False
    state, props, sig = "none", [], []
    i, t_start = 0, time.time()
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        bgr = to_portrait(bgr)
        H, W = bgr.shape[:2]
        t = i / fps
        if i % config.SEG_EVERY == 0:  # gates update at 10 Hz and hold their value in between
            cls_map, fr = pipe.ground(bgr)
            is_open = curb.update(t, curb_raw(fr))
            active = detect.update(t, fr["far"] >= dg["theta_far"] or fr["ahead"] >= dg["theta_ahead"] or is_open)
        if not active:
            if was_active:
                sm = SignalStateMachine(cfg, fps=fps)  # detector off: forget the signal state
            state, sig = "none", []
        else:
            if i % config.DETECTOR_EVERY == 0 or not was_active:
                props = pipe.det(bgr)
            sig = pipe.signals(bgr, props)  # the classifier always reads the current frame
            dets = [{"cls": s["state"], "conf": s["prob"], "xyxy": s["xyxy"]}
                    for s in sig if s["state"] in config.SPOKEN_STATES]
            d = sm.update(dets, W, H, t_sec=t)
            state = d.state.value
            if is_open and not was_open and state != "none":
                cues.append({"t": round(t, 2), "say": state, "why": "curb gate opened"})
            elif is_open and d.announce is not None:
                cues.append({"t": round(t, 2), "say": d.announce.value, "why": "state changed"})
        if cues and cues[-1]["t"] == round(t, 2):
            print(f"  {t:7.2f}s  say \"{cues[-1]['say'].replace('_', ' ')}\" ({cues[-1]['why']})")
        was_open, was_active = is_open, active
        if render:
            gate = "at curb" if is_open else ("approaching" if active else "sidewalk, detector off")
            img = draw_result(bgr, cls_map, pipe.seg.classes, sig, f"{t:6.1f}s  {state.upper()}  |  {gate}", out_w=540)
            if writer is None:
                writer = cv2.VideoWriter(str(out_dir / f"{path.stem}_pred.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps, (img.shape[1], img.shape[0]))
            writer.write(img)
        i += 1
        if i % 300 == 0:
            print(f"{i} frames ({i / (time.time() - t_start):.1f} fps)", flush=True)
    if writer is not None:
        writer.release()
    (out_dir / "cues.json").write_text(json.dumps({"video": path.name, "fps": fps, "frames": i, "cues": cues}, indent=2))
    print(f"{i} frames, {len(cues)} cues -> {out_dir / 'cues.json'}")
    return cues


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, required=True, help="image, folder of images, or video")
    ap.add_argument("--out", type=Path, default=config.ROOT / "results")
    ap.add_argument("--render", action="store_true", help="video: also write an annotated MP4")
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    pipe = Pipeline(ensure_weights())
    if a.input.is_file() and a.input.suffix.lower() in VIDEO_EXT:
        run_video(pipe, a.input, a.out, a.render)
    else:
        paths = list_images(a.input)
        if not paths:
            sys.exit(f"no images found in {a.input}")
        run_images(pipe, paths, a.out)


if __name__ == "__main__":
    main()
