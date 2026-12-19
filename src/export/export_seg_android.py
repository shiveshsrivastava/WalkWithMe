"""Export the curb-gating segmentation model (runs/seg/v1/best.pt) to LiteRT for the Android app.

  seg  in  (1, 512, 288, 4) float32 NHWC, RGBA in [0, 1], the upright portrait frame resized to 288x512
           (alpha ignored); ImageNet normalisation is in-graph.
       out (1, 64, 36, 8) float32: LR-ASPP class scores at stride 8 for other road curb sidewalk
           crosswalk, 3 x 0 pad. No upsampling and no argmax in-graph: the app takes the argmax per cell
           in a compute shader and counts street cells (road + crosswalk) in the gate regions.

Channel counts are multiples of 4 so that GPU buffer layouts equal the dense layout (see
export_android.py). Checks: output vs PyTorch on a real frame, the op list, and the gate inputs
(region street fractions) from the low-res map vs the full-res map used in src/temporal/eval_curb_gate.py.

Run:  conda activate cv && python src/export/export_seg_android.py
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from model import build_segmentation_model as build_model  # noqa: E402
from utils import MEAN, STD  # noqa: E402


class SegExport(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.backbone = model.backbone
        self.head = model.classifier
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x_rgba: torch.Tensor) -> torch.Tensor:
        x = (x_rgba[..., :3].permute(0, 3, 1, 2) - self.mean) / self.std
        y = self.head(self.backbone(x)).permute(0, 2, 3, 1)  # (1, 64, 36, C) logits at stride 8
        pad = (-y.shape[-1]) % 4  # channels to a multiple of 4: GPU layout == dense layout
        return torch.cat([y, torch.zeros_like(y[..., :pad])], dim=-1) if pad else y


def op_list(tflite: Path) -> Counter:
    from ai_edge_litert.interpreter import Interpreter
    it = Interpreter(model_path=str(tflite))
    return Counter(d["op_name"] for d in it._get_ops_details())


def frame_rgba(t: float, W: int, H: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(ROOT / "data/seattle/seattle_3min_145_325.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round((t - 145.0) * 30)))
    ok, bgr = cap.read()
    assert ok
    if bgr.shape[1] > bgr.shape[0]:
        bgr = cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    rgb = cv2.cvtColor(cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    rgb = rgb.astype(np.float32) / 255.0
    return np.concatenate([rgb, np.ones_like(rgb[..., :1])], -1)[None]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, default=ROOT / "runs/seg/v1/best.pt")
    ap.add_argument("--frame-t", type=float, default=300.0, help="clip time of the test frame (crossing 2, at the curb)")
    ap.add_argument("--out", type=Path, default=ROOT / "exports" / "android")
    ap.add_argument("--name", default="seg_v1_288x512", help="output file stem")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    import litert_torch

    ck = torch.load(a.weights, map_location="cpu", weights_only=False)
    CLASSES, W, H = tuple(ck["classes"]), ck["w"], ck["h"]
    model = build_model(len(CLASSES), pretrained=False, dilated=ck.get("dilated", True),
                        backbone_name=ck.get("backbone", "small"))
    model.load_state_dict(ck["model"])
    seg = SegExport(model.eval()).eval()

    x = frame_rgba(a.frame_t, W, H).astype(np.float32)
    with torch.no_grad():
        pt = seg(torch.from_numpy(x)).numpy()
        full = model((torch.from_numpy(x[..., :3]).permute(0, 3, 1, 2) - seg.mean) / seg.std)["out"].argmax(1)[0].numpy()
    path = a.out / f"{a.name}.tflite"
    edge = litert_torch.convert(seg, (torch.from_numpy(x),))
    edge.export(str(path))
    lt = np.asarray(edge(x))
    low = lt[0, :, :, :len(CLASSES)].argmax(-1)
    agree = float((cv2.resize(low.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) == full).mean())
    summary = {
        "tflite": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path), "size_mb": round(path.stat().st_size / 1e6, 2),
        "frame_t": a.frame_t, "out_shape": list(lt.shape), "max_abs_logit_diff": float(np.abs(pt - lt).max()),
        "lowres_vs_fullres_pixel_agreement": round(agree, 4),
        "class_share_lowres": {c: round(float((low == i).mean()), 3) for i, c in enumerate(CLASSES)},
        "ops": dict(op_list(path)), "weights_epoch": ck["epoch"], "sanpo_test_miou": ck["test"]["miou_eval"],
        "classes": list(CLASSES), "dilated": ck.get("dilated", True), "backbone": ck.get("backbone", "small"),
    }
    (a.out / f"export_{a.name}_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
