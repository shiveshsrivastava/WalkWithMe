# WalkWithMe

**An offline walk-signal assistant for pedestrians, running on a smartphone.** WalkWithMe watches the
phone camera while the user walks, recognises when they have reached a crosswalk, finds the
pedestrian signal and says whether it shows *walk*, *don't walk* or the *countdown*. Everything runs
on the phone; no network connection is needed.

EE P 596 final project, University of Washington.

![Demo output: sidewalk, don't walk, walk, countdown](demo/demo_preview.jpg)

> **Safety:** a false "walk" is the worst possible error, and every design choice and evaluation
> here is biased against it. This is a research prototype tested on recorded daytime footage. Do not
> rely on it to cross a street.

## Method

Reading a pedestrian signal from a single detector is hard: at the detector's 960×544 input a
signal 15–30 m away is only 15–40 px tall, and lowering the detector's threshold far enough to find
these signals also produces "walk" boxes on wet pavement, crosswalk stripes and vehicle lights. We
therefore split the problem into **finding** the signal and **reading** it:

1. **Curb gate:** an LR-ASPP MobileNetV3-Small segments *other / sidewalk / crosswalk* at 288×512.
   When crosswalk covers enough of the ground ahead, the user is at the curb and the app may speak;
   on the sidewalk the detector is switched off entirely.
2. **Proposals:** a YOLO26n detector runs at a low threshold (0.05) and only proposes up to 4 boxes;
   its own class output is ignored.
3. **State classifier:** a MobileNetV3-Small reads each box from a 96×96 crop of the
   **full-resolution** 4K frame (2× the box), with five classes: walk, don't walk, countdown,
   unlit/back of housing, and not a signal. The last two make it safe to reject false boxes.
4. **Temporal filter:** "walk" needs p ≥ 0.9 in 6 of the last 7 frames (4 in a row); any confident
   stop observation blocks it. A cue is spoken when the confirmed state changes at the curb.

On the smartphone the pipeline runs on the GPU with LiteRT at 53 fps (the Android app is kept in a
separate repository).

## Results (held-out crossing, daytime)

| Method | Signals found | Walk found | State right | False "walk" |
|---|---|---|---|---|
| Baseline A: YOLO26n, 3 classes, τ = 0.25 | 67.1% | 8 / 16 | 100% | 2 |
| Baseline A: YOLO26n, 3 classes, τ = 0.05 | 85.7% | 16 / 16 | 100% | 13 |
| Baseline B: multi-task YOLO26n-P2, τ = 0.05 | 78.6% | 10 / 16 | 100% | 3 |
| **Ours: proposals + crop classifier** | **85.7%** | **16 / 16** | 98.3% | **0** |

70 target signals (16 walk) plus 492 signal-free frames from a crossing never used for training.
Ablations on detector data, the walk threshold, segmentation variants and on-device speed are in the
report.

## Setup

```bash
git clone https://github.com/shiveshsrivastava/WalkWithMe.git
cd WalkWithMe
conda create -n walkwithme python=3.14 -y && conda activate walkwithme   # or any Python >= 3.10 env
pip install -r requirements.txt
```

A CUDA GPU is optional: the demo gives the same results on CPU (about 70 ms per 4K frame on a Ryzen 7 7840HS, 35 ms on an RTX 4060 Laptop GPU).

## Pre-trained models

The three checkpoints (15.6 MB in total) are attached to the
[**v1.0 release**](https://github.com/shiveshsrivastava/WalkWithMe/releases/tag/v1.0) and are
downloaded into `checkpoints/` automatically the first time the demo runs. To download them by hand:

```bash
cd checkpoints
for f in detector_yolo26n_ped_v4.pt state_classifier_mnv3s.pt segmentation_lraspp_mnv3s.pt; do
  curl -LO https://github.com/shiveshsrivastava/WalkWithMe/releases/download/v1.0/$f
done
```

## Run the demo

```bash
python demo/demo.py
```

It runs the full pipeline on the 7 frames in `demo/samples/`: 4K frames of the held-out crossing,
from walking on the sidewalk to waiting, crossing on walk and the countdown. Outputs go to
`results/demo/`.

### Expected output

```
frame                  predicted    expected     at crosswalk
01_sidewalk            none         none         False  ok
02_approach            none         none         False  ok
03_dont_walk           dont_walk    dont_walk    True   ok
04_dont_walk_near      dont_walk    dont_walk    True   ok
05_walk                walk         walk         True   ok
06_walk_crossing       walk         walk         True   ok
07_countdown           countdown    countdown    True   ok

7/7 frames as expected. Outputs in .../results/demo
```

- `results/demo/<frame>_pred.jpg`: the frame with the segmentation overlay (green sidewalk, cyan
  crosswalk), each signal box with its state and probability, and the frame's decision (as above).
- `results/demo/predictions.json`: per frame, the state, the crosswalk share of the ground regions
  used by the curb gate, and every box with its state, classifier probability and detector score.

Single images are classified without the temporal filter. To run the complete app logic on a video
(recorded with the phone held upright):

```bash
python src/main.py --input my_walk.mp4 --out results/my_walk --render
```

This writes `cues.json` (the time and reason of every spoken cue) and an annotated video. Images
or folders work too: `python src/main.py --input demo/samples --out results/demo`.

## Repository layout

```
src/
  main.py            entry point: image and video inference (curb gate -> detector -> classifier -> state machine)
  model.py           network definitions and inference wrappers (detector, state classifier, segmenter)
  utils.py           crops, normalisation, gate hysteresis, weight download, drawing
  config.py          every threshold of the pipeline and the training hyperparameters
  training/          training scripts for the three networks
  temporal/          temporal state machine
  tools/             dataset download and preparation
  export/            LiteRT export for the Android app
demo/                demo.py, the 7 sample frames and the README preview image
checkpoints/         pre-trained weights (downloaded)
results/             demo outputs
configs/             temporal-filter settings and the classifier label review
data/                dataset sources and rebuild steps (see data/README.md; data not included)
```

## Reproducing the models

All hyperparameters are in [src/config.py](src/config.py), and the training scripts take their
defaults from it, so the commands below reproduce the released checkpoints once the datasets are
rebuilt (see [data/README.md](data/README.md)). Training used one RTX 4060 Laptop GPU (8 GB).

| | Detector | State classifier | Segmentation |
|---|---|---|---|
| Script | `src/training/train.py` | `src/training/train_state_cls.py` | `src/training/train_seg.py --classes v2 --no-dilate` |
| Model | YOLO26n (COCO init), 2.6 M | MobileNetV3-Small (ImageNet init), 1.5 M | LR-ASPP MobileNetV3-Small (ImageNet init), 1.1 M |
| Data | ped_v4: 6,105 images (3,407 background) | crops_v1 (3× box, 144 px) | SANPO-Real sidewalk / crosswalk frames |
| Input | 960 (portrait letterbox 960×544) | 96×96 (2× box window) | 288×512 portrait |
| Epochs / batch | 30 / 16 | 30 / 128 | 40 / 16 |
| Optimiser | AdamW, lr 1.43e-3 (Ultralytics auto) | AdamW, lr 1e-3, wd 1e-4, cosine | AdamW, lr 1e-3, wd 1e-4, cosine |
| Augmentation | mosaic, flips, log-uniform zoom-out [0.03, 1], blur + noise, no hue shift | box jitter (1.6–2.6×, ±15%), colour jitter, no hue / flips, balanced sampling | flips, colour jitter, HDR tone |

## Acknowledgments

- [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics) (AGPL-3.0) for the detector and training framework.
- [torchvision](https://github.com/pytorch/vision) for MobileNetV3 and LR-ASPP.
- Datasets: [SANPO](https://github.com/google-research-datasets/sanpo_dataset) (Google Research),
  [COCO](https://cocodataset.org), [TLoNY](https://huggingface.co/datasets/mehmetkeremturkcan/traffic-lights-of-new-york),
  Roboflow Universe sets [auralvision](https://universe.roboflow.com/merlimar-zt8am/auralvision),
  [gb_glasses](https://universe.roboflow.com/gbglasses/gb_glasses)
  and [pedestrian-signals](https://universe.roboflow.com/uci-senior-project/pedestrian-signals).
- [LiteRT](https://ai.google.dev/edge/litert) for on-device inference.
