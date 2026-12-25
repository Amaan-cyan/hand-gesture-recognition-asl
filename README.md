# Hand Gesture Recognition — ASL Letters

Real-time hand-gesture recognition from a webcam: the app detects a hand,
extracts its 21 landmarks with MediaPipe Hands, and classifies the sign with
two small TensorFlow Lite models.

- **Static signs** — 27 classes: the ASL alphabet **A–Z** plus **HELLO**,
  classified from a single frame's landmark coordinates.
- **Motion gestures** — 4 classes: **Stop**, **Clockwise**,
  **Counter Clockwise**, **Move**, classified from the recent trajectory of
  the index fingertip.

## How it works

1. OpenCV captures webcam frames.
2. MediaPipe Hands returns 21 (x, y) landmarks per detected hand.
3. Landmarks are normalised relative to the wrist and scaled, giving a
   42-value feature vector that is independent of hand position and size.
4. A small MLP (exported to TensorFlow Lite) maps that vector to one of the
   27 static classes. A second MLP maps the last 16 fingertip positions
   (32 values) to one of the 4 motion classes.
5. The predicted label and bounding box are drawn back onto the frame.

## Dataset and models

Both datasets were collected with the app's built-in logging modes
(see below) and are included in this repo:

| Dataset | Samples | Features | Classes |
| --- | ---: | ---: | ---: |
| `model/keypoint_classifier/keypoint.csv` | 21,104 | 42 landmark coordinates | 27 |
| `model/point_history_classifier/point_history.csv` | 5,296 | 32 trajectory coordinates | 4 |

Training notebooks (run from the repo root):

- `keypoint_classification_EN.ipynb` — static-sign classifier;
  final validation accuracy ≈ **88%**.
- `point_history_classification.ipynb` — motion-gesture classifier;
  final validation accuracy ≈ **97%**.

Trained weights ship as both `.hdf5` (Keras) and `.tflite` (inference).

## Run it

Requires Python 3.10 or 3.11 and a webcam.

```bash
pip install -r requirements.txt
python app.py
```

Options: `--device` (camera index, default 0), `--width`, `--height`,
`--min_detection_confidence`, `--min_tracking_confidence`,
`--use_static_image_mode`.

Press **ESC** to quit.

## Collecting more data

The app doubles as its own data-collection tool:

- Press **k** for keypoint-logging mode, then a digit **0–9** to choose the
  class ID; each frame appends a labelled sample to `keypoint.csv`.
- Press **h** for point-history mode, then a digit **0–9**; samples append
  to `point_history.csv`.
- Press **n** to return to normal recognition mode.

## Project structure

```
app.py                          # webcam app: capture, inference, overlay, logging
utils/cvfpscalc.py              # FPS counter
model/
  keypoint_classifier/          # static-sign model, labels, dataset
  point_history_classifier/     # motion-gesture model, labels, dataset
keypoint_classification_EN.ipynb
point_history_classification.ipynb
```

## Credits

The app structure follows the open-source MediaPipe hand-gesture sample
pattern (landmark extraction + lightweight MLP classifiers); the ASL
27-class dataset and models in this repo were collected and trained for
this project.
