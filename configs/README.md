# configs

| File | What it is |
|---|---|
| `temporal_two_stage.yaml` | state machine: classifier floors (walk 0.9, stop 0.5), K-of-M windows (walk 6 of 7 with 4 in a row, stop 3 of 4), holds, announcement cooldown |
| `crops_review_v1.json` | hand review of the classifier crops (relabels and drops) read by `src/tools/build_crops.py` |
| `ped_v*.yaml` | dataset YAMLs written by `src/tools/build_dataset.py` (git-ignored: they hold a local absolute path) |

Hyperparameters of the pipeline and of training are in `src/config.py`.
