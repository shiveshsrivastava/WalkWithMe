# results

Outputs of `demo/demo.py` and `src/main.py` are written here (git-ignored):

- `results/demo/<sample>_pred.jpg`: sample frame with the segmentation overlay (green = sidewalk,
  cyan = crosswalk), every classified signal box with its state and probability, and a banner with
  the frame's state and whether the user is at a crosswalk.
- `results/demo/predictions.json`: per frame, the state, the crosswalk share of the `ahead`, `near`
  and `far` regions, every box (state, probability, detector score) and the run time.
- Video mode (`src/main.py --input clip.mp4 --render`): `cues.json` with the time and reason of each
  spoken cue, and `<clip>_pred.mp4`.
