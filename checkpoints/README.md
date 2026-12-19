# checkpoints

Pre-trained weights go here. `demo/demo.py` and `src/main.py` download them automatically on the
first run; to fetch them by hand, download the three files from the
[v1.0 release](https://github.com/shiveshsrivastava/WalkWithMe/releases/tag/v1.0) into this folder.

| File | Network | Size | Trained by |
|---|---|---|---|
| `detector_yolo26n_ped_v4.pt` | YOLO26n signal detector (Ultralytics checkpoint), ped_v4 data | 5.3 MB | `src/training/train.py` |
| `state_classifier_mnv3s.pt` | MobileNetV3-Small state classifier, 96×96 crops, 5 classes | 6.0 MB | `src/training/train_state_cls.py` |
| `segmentation_lraspp_mnv3s.pt` | LR-ASPP MobileNetV3-Small, other / sidewalk / crosswalk, 288×512 | 4.3 MB | `src/training/train_seg.py --classes v2 --no-dilate` |

The classifier and segmentation files are dicts with the `state_dict` under `model` and their input
settings (`classes`, `px`/`ctx` or `w`/`h`/`dilated`), which `src/model.py` reads when loading.
The `.pt` files are git-ignored.
