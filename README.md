# Helmet Surveillance System

A lightweight helmet detection surveillance project. It includes a small, pluggable detection pipeline, a demo runner that produces synthetic images, a Flask-based live MJPEG stream for visualization, and a simple training script for a CPU-friendly baseline classifier.

This README explains how to run the demo, train the baseline classifier, and upload the project to GitHub.

## Features
- Live MJPEG stream with annotated detections (Flask)
- Pluggable detector abstraction (heuristic + optional trained classifier)
- Demo runner that generates synthetic images for quick sanity checks
- Simple training script (HOG-like / LinearSVC baseline) for helmet vs no-helmet

## Repo layout (important files)
- `src/app.py` — Flask app and MJPEG streaming endpoints (`/video_feed`) and `/latest` JSON
- `src/camera/pipeline.py` — `VideoCamera` implementation and frame persistence
- `src/detectors/helmet_detector_impl.py` — detector implementation (heuristic + optional classifier)
# Helmet Surveillance System — Detailed README

This repository implements a small helmet-detection surveillance pipeline intended for quick experimentation and local demos. It is designed to be minimal, modular, and easy to extend with a proper ML detector.

This README documents the project structure, runtime flow, dataset layout, training/evaluation scripts, how the detector integrates with the camera pipeline and Flask app, and step-by-step commands to run, train, and push to GitHub.

## High-level architecture and flow

ASCII flow (components and data flow):

```
Camera / Video Source
	  |
	  v
  src/camera/pipeline.py  (VideoCamera)
	  | frames (numpy BGR)
	  v
  src/detectors/helmet_detector_impl.py
	  | detect(frame) -> [ {bbox, confidence, label}, ... ]
	  v
  src/camera/pipeline.py  (annotate + save) -> stored_images/
	  |
	  v
  src/app.py  (Flask) -> /video_feed (MJPEG) + /latest (JSON)
```

Contract: the detector exposes a single method:

- `HelmetDetector.detect(frame)`
  - input: frame as numpy BGR image (or a string path for unit-test/demo fallback)
  - output: list of detections, each a dict: `{"bbox": [x,y,w,h], "confidence": float, "label": "helmet"|"no_helmet"}`

Notes on integration:

- `src/camera/pipeline.py` uses the detector to get detections for each frame, draws annotations, and maintains a rolling `latest` JSON object accessible via `src/app.py`.
- When `models/classifier.pkl` is present, the detector will use the saved scaler + classifier to classify cropped candidate helmet regions (fast LinearSVC baseline). Otherwise it falls back to a color/brightness heuristic that uses OpenCV.

## Repository layout (what matters)

Important files and directories (roots relative to repository root):

- `src/`
  - `app.py` — Flask web app. Serves `/` (UI), `/video_feed` (MJPEG), `/latest` (JSON of last detections).
  - `run_demo.py` — Small CLI to generate demo images and exercise the detector in terminal.
  - `camera/pipeline.py` — `VideoCamera` class, annotation, and storage logic. Saves annotated frames to `stored_images/`.
  - `detectors/helmet_detector_impl.py` — Heuristic detector + optional classifier integration. Main detection logic used by the app.
  - `utils/io.py`, `utils/visualization.py` — helpers.

- `scripts/`
  - `train_classifier.py` — Fast baseline training script (resized grayscale + LinearSVC). Loads YOLO-format labels from `train/` and `val/`, trains and saves `models/classifier.pkl`.

- `train/`, `val/` — dataset folders (images + YOLO-format labels under `labels/`). The included dataset in this repo contains sample images and labels.
- `classes.txt` — list of class names (one per line). Order must match class ids in label files.
- `coco128.yaml` — small config pointing to train/val paths and class names (used for convenience; may be adapted for other tooling).
- `models/` — where trained models are saved (e.g., `models/classifier.pkl`).
- `stored_images/` — annotated outputs saved by the camera pipeline (organized under `helmet/`, `no_helmet/`, `demo/`).

## Dataset format and labels

This project expects YOLO-format labels:

- Per-image label files: `train/labels/<image_basename>.txt`
- Each line: `class_id x_center y_center width height` (all normalized to [0,1])
- Images are in `train/images/` and `val/images/`.

Classes are defined in `classes.txt` (example):

```
with helmet
without helmet
rider
number plate
```

The quick classifier script uses only class ids 0 (with helmet) and 1 (without helmet). If your data uses different order, update `classes.txt` or re-map ids when training.

## Quick local setup and run (Windows PowerShell)

Prerequisites: Python 3.8+ (3.10 recommended). Create a virtual environment and install dependencies below.

```powershell
cd C:\path\to\helmet-surveillance-system
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# For a minimal demo (faster install):
# pip install flask opencv-python numpy scikit-learn pillow joblib
```

Run the demo (quick):

```powershell
python src/run_demo.py --source sample
```

Train the baseline classifier (fast, CPU):

```powershell
python scripts/train_classifier.py
```

Run the Flask app (open http://127.0.0.1:5000/):

```powershell
python -m src.app
```

Notes:

- If you see `ModuleNotFoundError: No module named 'cv2'`, install `opencv-python`.
- The server runs on 0.0.0.0:5000 by default (accessible on localhost).

## Training script details (`scripts/train_classifier.py`)

Purpose: a quick baseline classifier to separate helmet vs no-helmet instances using a small dataset. It is intentionally simple so it runs on CPU quickly.

Behavior:

- Parses YOLO label files in `train/labels` and `val/labels`.
- For each object of class 0 or 1, crops the image box, converts to grayscale, resizes to 64x64, flattens into a feature vector.
- Scales features using StandardScaler and trains a `LinearSVC` (scikit-learn).
- Evaluates on the `val/` set and prints accuracy, confusion matrix, classification report.
- Saves `models/classifier.pkl` containing `{'scaler': scaler, 'clf': clf}`.

When to use: good for quick baseline, debugging, or to improve heuristic outputs. For production-quality results, consider transfer-learning with a CNN.

## How the detector uses the saved classifier

- On initialization, `HelmetDetector` looks for `models/classifier.pkl`. If found, it will load `scaler` and `clf`.
- During detection, candidate head/helmet regions are cropped, resized to 64x64 grayscale, scaled using the saved scaler and classified by the SVC.
- The classifier's prediction is converted into a confidence score (0.95 for predicted helmet, 0.05 otherwise) and used to decide label.
- If no classifier is present or inference fails, the detector falls back to a color/brightness heuristic (HSV thresholding + brightness check).

## Annotated outputs and storage

- `src/camera/pipeline.py` will save annotated frames under `stored_images/helmet/`, `stored_images/no_helmet/`, and `stored_images/demo/`.
- Filenames include timestamps so you can use them to build a dataset for re-training.

## Tests

Run unit tests (pytest):

```powershell
pip install pytest
python -m pytest -q
```

There are minimal tests in `tests/test_detection.py` to ensure the detector interface behaves as expected.

## Development notes and recommended next steps

- Dataset: the included dataset is small (roughly ~100 train images, ~20 val). To improve accuracy, collect more diverse images and annotate them in YOLO format.
- Augmentation: add flips, brightness/contrast, rotations to expand your training set.
- Feature upgrade: replace the LinearSVC baseline with transfer-learning (MobileNet/ResNet) using PyTorch or TensorFlow if you have more compute and data.
- Deployment: swap Flask dev server for a WSGI server (gunicorn/uvicorn behind nginx) for production.

## Pushing to GitHub (concise)

1. Create a new empty repository on GitHub and copy the HTTPS remote URL.
2. From project root:

```powershell
git init
git add .
git commit -m "Initial commit: helmet-surveillance-system"
git remote add origin https://github.com/<USERNAME>/<REPO>.git
git branch -M main
git push -u origin main
```

Tip: add `models/`, `stored_images/`, and `.venv/` to `.gitignore` before committing to avoid large files.

## Troubleshooting

- Failing imports: ensure your virtual environment is activated and required packages are installed.
- Camera errors: check OS camera permissions and that no other application is using the camera.
- False positives: collect more labeled negative samples and retrain, or tune the detection thresholds.

## License

MIT — see the `LICENSE` file for details.
