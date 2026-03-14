# 🪖 ML Surveillance System – Helmet Detection
 
An AI-powered computer vision system that detects whether motorcycle riders are wearing helmets in real-time video feeds. Built using deep learning and OpenCV, this project is designed for road safety enforcement and can be integrated with CCTV surveillance infrastructure.
 
---
 
## 📌 Features
 
- Real-time helmet / no-helmet detection from video streams or camera feeds
- COCO-based object detection with custom class labels
- Bounding box visualization with classification labels
- Modular project structure with separate `src`, `scripts`, `tests`, and `notebooks`
- Docker support for containerized deployment
- Experiment tracking via `experiments/` directory
- Stored image outputs for review and audit
 
---
 
## 🛠️ Tech Stack
 
| Category | Tools |
|---|---|
| Language | Python 3.13 |
| Deep Learning | TensorFlow, scikit-learn |
| Computer Vision | OpenCV |
| Data Format | COCO128 |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib |
| Utilities | imutils, tqdm, PyYAML, ffmpeg-python |
| Containerization | Docker |
| Testing | pytest |
 
---
 
## 📁 Project Structure
 
```
helmet-surveillance-system/
│
├── src/                   # Core source code
├── scripts/               # Helper and automation scripts
├── configs/               # Model and training configs
├── data/                  # Dataset
├── train/                 # Training data
├── val/                   # Validation data
├── models/                # Saved model weights
├── notebooks/             # Jupyter notebooks
├── experiments/           # Experiment logs
├── stored_images/         # Output detection images
├── tests/                 # Unit tests
│
├── classes.txt            # Class labels (Helmet, No Helmet)
├── coco128.yaml           # COCO dataset config
├── setup.py               # Package setup
├── Dockerfile             # Docker config
└── requirements.txt       # Dependencies
```
 
---
 
## ⚙️ Installation
 
```bash
git clone https://github.com/vara910/Helmet-Surveillance-System.git
cd Helmet-Surveillance-System
pip install -r requirements.txt
```
 
---
 
## 🚀 Usage
 
```bash
# Run on a video file
python src/main.py --source path/to/video.mp4
 
# Run on webcam
python src/main.py --source 0
```
 
---
 
## 🧪 Running Tests
 
```bash
pytest tests/
```
 
---
 
 
## 📄 License
 
Licensed under the terms in the [LICENSE](LICENSE) file.
```
 
---
