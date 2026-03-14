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
- `src/run_demo.py` — create sample images and run detector from terminal
- `scripts/train_classifier.py` — training + evaluation for a baseline classifier
- `models/classifier.pkl` — (generated) saved scaler + classifier after training

## Quickstart (Windows PowerShell)

Prerequisites: Python 3.10+ recommended.

1) Clone the repo and create a virtual environment

```powershell
git clone <your-repo-url>
cd helmet-surveillance-system
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2) Install dependencies

```powershell
pip install -r requirements.txt
# For a minimal demo you can also install only:
# pip install flask opencv-python numpy scikit-learn pillow joblib
```

3) Run the demo (quick, terminal output)

```powershell
python src/run_demo.py --source sample
```

This creates two synthetic images (`data/demo/sample_with_helmet.jpg` and `data/demo/sample_without_helmet.jpg`) and prints detection results.

4) (Optional) Train the quick baseline classifier

```powershell
python scripts/train_classifier.py
```

This trains a small LinearSVC on the dataset under `train/` and `val/`, prints validation accuracy, and saves `models/classifier.pkl`.

5) Run the Flask web app (live stream + JSON)

```powershell
python -m src.app
```

Open your browser at http://127.0.0.1:5000/ to view the stream and the latest detection JSON.

## Dataset format
The repository contains `train/` and `val/` directories in YOLO format: images under `train/images` and `val/images`, with matching label files `train/labels/*.txt` and `val/labels/*.txt`. Labels follow YOLO format: `class x_center y_center width height` (normalized).

Class ordering is defined in `classes.txt` (example):

```
with helmet
without helmet
rider
number plate
```

The quick classifier script uses class ids 0 (with helmet) and 1 (without helmet).

## Pushing to GitHub (step-by-step)
Follow these steps in PowerShell from the repository root to push the project to a new GitHub repository.

1) Create a new empty repository on GitHub (via the website). Copy the `git` remote URL (HTTPS is simplest).

2) Run the following commands locally:

```powershell
# initialize (if not already a git repo)
git init
git add .
git commit -m "Initial commit: helmet-surveillance-system"

# add remote - replace <REMOTE_URL> with the GitHub HTTPS URL shown when you create the repo
git remote add origin <REMOTE_URL>
git branch -M main
git push -u origin main
```

If Git prompts for credentials when pushing over HTTPS, you can:
- Use a personal access token (recommended) instead of your password. Create a token on GitHub (Settings → Developer settings → Personal access tokens), then use it as the password when prompted.
- Or configure SSH keys and use the SSH remote URL instead.

## Recommended .gitignore additions
- `.venv/` or any virtual environment folder
- `models/` (optionally) if you don't want to push large trained models
- `__pycache__/`, `.pytest_cache/`, `*.pyc`, and OS files like `Thumbs.db`

## Troubleshooting & notes
- If the Flask page shows a plain welcome message, restart the server after code changes.
- If you get `ModuleNotFoundError: No module named 'cv2'`, install OpenCV: `pip install opencv-python`.
- The built-in heuristic detector is intentionally simple. For production-quality detection, use the `scripts/train_classifier.py` baseline as a starting point and consider transfer-learning (PyTorch/TensorFlow) with data augmentation.

## License
MIT — see the `LICENSE` file.
