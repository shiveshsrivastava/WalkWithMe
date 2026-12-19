# data

The datasets are not stored in this repository (all folders under `data/` are git-ignored). This
file lists where each one comes from and how the training sets are rebuilt. **The demo needs none
of this**: it runs on the 7 frames in `demo/samples/`.

Rule: never edit files in `raw/`. Scripts read from `raw/` and write to `processed/`.

## Public sources

| Folder | Source | Used for | License |
|---|---|---|---|
| `raw/roboflow/auralvision/` | [Roboflow: auralvision v3](https://universe.roboflow.com/merlimar-zt8am/auralvision) | detector (walk / don't walk / countdown boxes, signal-free negatives) | CC BY 4.0 |
| `raw/roboflow/gb_glasses/` | [Roboflow: gb_glasses v1](https://universe.roboflow.com/gbglasses/gb_glasses) | detector | CC BY 4.0 |
| `raw/roboflow/uci_ped_signals/` | [Roboflow: pedestrian-signals v10](https://universe.roboflow.com/uci-senior-project/pedestrian-signals) | detector | CC BY 4.0 |
| `raw/coco_tl/` | [COCO 2017](https://cocodataset.org) images with a `traffic light` box; labels from Ultralytics `coco2017labels.zip` | street-level pedestrian signals and vehicle-light hard negatives, checked by eye | annotations CC BY 4.0, images Flickr |
| `raw/nyc_tlony/` | [TLoNY: Traffic Lights of New York](https://huggingface.co/datasets/mehmetkeremturkcan/traffic-lights-of-new-york) (Unsplash photos, YOLO boxes) | independent day test set (`test_nyc`) | Unsplash images |
| `raw/sanpo/` | [SANPO-Real](https://github.com/google-research-datasets/sanpo_dataset) (Google Research), human-annotated frames with sidewalk or crosswalk only, downscaled to 1280 px | segmentation (curb gate) | CC BY 4.0 |

## Own recordings

`seattle/`: smartphone photos and a 3-minute 4K walk through two signalised crossings in Seattle.
Crossing 1 (218–247 s) is used for training; crossing 2 (282–325 s) and the photos are the held-out
test set of the report. They are not published; the 7 frames in `demo/samples/` come from crossing 2.

## Rebuilding the training sets

```bash
python src/tools/roboflow_download.py          # needs ROBOFLOW_API_KEY in .env
python src/tools/download_coco_tl.py
python src/tools/download_sanpo.py
python src/tools/mine_coco_tl.py               # candidate COCO signal boxes for review
python src/tools/prepare_ped_v4_sources.py     # keeps the boxes verified by eye + crossing-1 frames
python src/tools/build_dataset.py --negatives --countdown --dedup-train --coco --seattle-c1 --name ped_v4
python src/tools/build_crops.py                # 144 px classifier crops -> processed/crops_v1
```

`build_dataset.py` pools the three Roboflow sets, groups near-duplicate images (dHash) and splits
whole groups 80/10/10, because the published splits of these sets overlap. It writes
`configs/ped_v4.yaml` with the absolute path of `processed/ped_v4` on your machine. Earlier
versions: `ped_v1` (no flags), `ped_v2` (`--negatives`), `ped_v3` (`--negatives --countdown`).

Crop labels for the classifier were reviewed by hand (`configs/crops_review_v1.json`). Note that
about a quarter to a third of the 234 `bg_coco` "not_signal" crops actually contain lit signals
(see the report's limitations).
