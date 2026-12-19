"""Export the two-stage pipeline (ped_v4 detector + state classifier) to LiteRT for the Android app.

Both models are exported so that EVERY op can run on the LiteRT GPU delegate and the app can feed and
read them through GL buffers without CPU copies:

  detector   in  (1, 960, 544, 4) float32 NHWC, RGBA in [0, 1], letterboxed portrait (grey 114/255 pad);
                 the alpha channel is ignored (sliced off in-graph).
             out (1, 10710, 8) float32: per anchor x1 y1 x2 y2 (input px), walk dont_walk countdown
                 scores (sigmoid), 0 pad. This is ped_v4's NMS-free one-to-one head WITHOUT ultralytics'
                 in-graph top-k (TopK / Gather tend to fall back to CPU); the app picks the top
                 proposals in a compute shader.
  classifier in  (4, 96, 96, 4) float32 NHWC, RGBA in [0, 1]: 4 crops (2x box, centred) from the
                 full-res frame; ImageNet normalisation is in-graph.
             out (4, 8) float32: softmax over walk dont_walk countdown unlit_or_back not_signal, 3 x 0 pad.

Channel counts are 4 / 8 on purpose: LiteRT GPU buffers pack channels in groups of 4 (PHWC4), so with
C % 4 == 0 the GL buffer layout equals the dense tensor layout.

Checks: every tensor vs PyTorch on a real frame, the detector's top proposals vs ultralytics'
own NMS-free predict on the same letterboxed input, and the op list of each .tflite.

Run:  conda activate cv && python src/export/export_android.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "False")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import cv2
import numpy as np
import torch
import torch.nn as nn

DET_H, DET_W = 960, 544
CLS_N, CLS_PX = 4, 96


class DetectorRaw(nn.Module):
    def __init__(self, det_model: nn.Module) -> None:
        super().__init__()
        # det_model must already be fused: fuse() moves the one-to-one (NMS-free) weights into cv2/cv3
        # and drops the one-to-many branch, after which the head reports end2end=False and returns the
        # decoded (B, 4 + nc, N) tensor without top-k. xyxy=True keeps boxes as corners, not xywh.
        self.m = det_model
        head = self.m.model[-1]
        assert getattr(head, "one2one_cv2", None) is None, "fuse() the model first"
        head.export = True
        head.xyxy = True

    def forward(self, x_rgba: torch.Tensor) -> torch.Tensor:
        x = x_rgba[..., :3].permute(0, 3, 1, 2)
        y = self.m(x).permute(0, 2, 1)  # (1, N, 7): x1 y1 x2 y2 in input px, 3 sigmoid scores
        return torch.cat([y, torch.zeros_like(y[..., :1])], dim=-1)


class ClassifierExport(nn.Module):
    def __init__(self, net: nn.Module, mean, std) -> None:
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x_rgba: torch.Tensor) -> torch.Tensor:
        x = (x_rgba[..., :3].permute(0, 3, 1, 2) - self.mean) / self.std
        p = torch.softmax(self.net(x), dim=1)  # (N, 5)
        return torch.cat([p, torch.zeros_like(p[:, :3])], dim=1)


def letterbox_rgba(bgr: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """Portrait letterbox exactly as the app's shader does it: scale to fit 544x960, centre, grey 114."""
    h, w = bgr.shape[:2]
    s = min(DET_W / w, DET_H / h)
    nw, nh = round(w * s), round(h * s)
    ox, oy = (DET_W - nw) / 2, (DET_H - nh) / 2
    canvas = np.full((DET_H, DET_W, 3), 114, np.uint8)
    canvas[int(oy):int(oy) + nh, int(ox):int(ox) + nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgba = np.concatenate([rgb, np.ones_like(rgb[..., :1])], axis=-1)
    return rgba[None], s, ox, oy


def op_list(tflite: Path) -> Counter:
    from ai_edge_litert.interpreter import Interpreter
    it = Interpreter(model_path=str(tflite))
    return Counter(d["op_name"] for d in it._get_ops_details())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", type=Path, default=ROOT / "runs/train/ped_v4_y26n_960_b16/weights/best.pt")
    ap.add_argument("--cls", type=Path, default=ROOT / "runs/state_cls/v1/best.pt")
    ap.add_argument("--frame-t", type=float, default=312.0, help="Seattle clip time used as the test frame (walk phase)")
    ap.add_argument("--out", type=Path, default=ROOT / "exports" / "android")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    import litert_torch
    from ultralytics import YOLO
    from config import STATES as CLASSES
    from model import build_state_classifier
    from utils import square_crop, window

    # Test frame: full-res 4K portrait from the Seattle clip.
    cap = cv2.VideoCapture(str(ROOT / "data/seattle/seattle_3min_145_325.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round((a.frame_t - 145.0) * 30)))
    ok, bgr = cap.read()
    assert ok
    if bgr.shape[1] > bgr.shape[0]:
        bgr = cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    x_det, s, ox, oy = letterbox_rgba(bgr)
    summary: dict = {"frame_t": a.frame_t}

    # ---------------- detector ----------------
    yolo = YOLO(str(a.det))
    det = DetectorRaw(yolo.model.float().fuse().eval()).eval()
    xt = torch.from_numpy(x_det)
    with torch.no_grad():
        pt_det = det(xt).numpy()
    det_path = a.out / "detector_ped_v4_960x544_raw.tflite"
    edge = litert_torch.convert(det, (xt,))
    edge.export(str(det_path))
    lt_det = np.asarray(edge(x_det))
    scores_pt, scores_lt = pt_det[0, :, 4:7].max(1), lt_det[0, :, 4:7].max(1)
    top_pt = np.argsort(-scores_pt)[:CLS_N]
    top_lt = np.argsort(-scores_lt)[:CLS_N]
    summary["detector"] = {
        "tflite": str(det_path.relative_to(ROOT)), "size_mb": round(det_path.stat().st_size / 1e6, 2),
        "out_shape": list(lt_det.shape), "max_abs_score": float(np.abs(pt_det[..., 4:7] - lt_det[..., 4:7]).max()),
        "max_abs_box_top": float(np.abs(pt_det[0, top_pt, :4] - lt_det[0, top_pt, :4]).max()),
        "same_top4": bool(set(top_pt) == set(top_lt)), "ops": dict(op_list(det_path))}

    # Same-head reference: ultralytics' own NMS-free predict on the same letterboxed tensor.
    ref = YOLO(str(a.det))
    r = ref.predict(torch.from_numpy(x_det[..., :3]).permute(0, 3, 1, 2).contiguous(), imgsz=(DET_H, DET_W),
                    conf=0.05, verbose=False)[0]
    ref_boxes = [(b.tolist(), float(c)) for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())]
    summary["detector"]["ultralytics_top"] = [[round(v, 1) for v in b] + [round(c, 4)] for b, c in ref_boxes[:CLS_N]]
    summary["detector"]["export_top"] = [[round(float(v), 1) for v in lt_det[0, i, :4]] + [round(float(scores_lt[i]), 4)]
                                         for i in top_lt]

    # ---------------- classifier ----------------
    ck = torch.load(a.cls, map_location="cpu", weights_only=False)
    net = build_state_classifier(len(CLASSES))
    net.load_state_dict(ck["model"])
    clf = ClassifierExport(net.eval(), ck["mean"], ck["std"]).eval()
    # Inputs: crops around the detector's top proposals, mapped back to the full-res frame.
    crops = []
    for i in top_lt:
        x0, y0, x1, y1 = lt_det[0, i, :4]
        box = [(x0 - ox) / s, (y0 - oy) / s, (x1 - ox) / s, (y1 - oy) / s]
        c = window(square_crop(bgr, box), ck["ctx"], 0.0, 0.0, CLS_PX)
        rgb = cv2.cvtColor(c, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        crops.append(np.concatenate([rgb, np.ones_like(rgb[..., :1])], -1))
    x_cls = np.stack(crops).astype(np.float32)
    with torch.no_grad():
        pt_cls = clf(torch.from_numpy(x_cls)).numpy()
    cls_path = a.out / "state_cls_v1_b4_96.tflite"
    edge_c = litert_torch.convert(clf, (torch.from_numpy(x_cls),))
    edge_c.export(str(cls_path))
    lt_cls = np.asarray(edge_c(x_cls))
    summary["classifier"] = {
        "tflite": str(cls_path.relative_to(ROOT)), "size_mb": round(cls_path.stat().st_size / 1e6, 2),
        "out_shape": list(lt_cls.shape), "max_abs_prob": float(np.abs(pt_cls - lt_cls).max()),
        "pred": [CLASSES[int(p[:5].argmax())] + f" {p[:5].max():.3f}" for p in lt_cls], "ops": dict(op_list(cls_path))}

    (a.out / "export_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
