"""Train a quick helmet vs no-helmet classifier (fast baseline).

This script expects YOLO-format labels in:
 - train/images/*.jpg
 - train/labels/*.txt
 - val/images/*.jpg
 - val/labels/*.txt

It trains a LinearSVC on resized grayscale crops (64x64) and saves the model
to `models/classifier.pkl`.
"""
import os
import glob
try:
    import cv2
    _HAS_CV2 = True
except Exception:
    cv2 = None
    _HAS_CV2 = False
from PIL import Image
import numpy as np
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
TRAIN_IMG_DIR = os.path.join(ROOT, 'train', 'images')
TRAIN_LABEL_DIR = os.path.join(ROOT, 'train', 'labels')
VAL_IMG_DIR = os.path.join(ROOT, 'val', 'images')
VAL_LABEL_DIR = os.path.join(ROOT, 'val', 'labels')
MODEL_OUT = os.path.join(ROOT, 'models', 'classifier.pkl')

IMG_SIZE = (64, 64)


def read_yolo_labels(label_path, img_w, img_h):
    items = []
    with open(label_path, 'r', encoding='utf-8') as f:
        for line in f.readlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            cls = int(parts[0])
            x_c, y_c, w, h = map(float, parts[1:5])
            # convert from normalized to pixels
            x_c *= img_w
            y_c *= img_h
            w *= img_w
            h *= img_h
            x1 = int(x_c - w / 2)
            y1 = int(y_c - h / 2)
            x2 = int(x_c + w / 2)
            y2 = int(y_c + h / 2)
            items.append((cls, max(0, x1), max(0, y1), min(img_w, x2), min(img_h, y2)))
    return items


def extract_instances(img_dir, label_dir, target_classes=(0, 1)):
    X = []
    y = []
    img_paths = glob.glob(os.path.join(img_dir, '*'))
    img_map = {os.path.splitext(os.path.basename(p))[0]: p for p in img_paths}
    label_paths = glob.glob(os.path.join(label_dir, '*.txt'))
    for lp in label_paths:
        base = os.path.splitext(os.path.basename(lp))[0]
        if base not in img_map:
            continue
        img_path = img_map[base]
        try:
            if _HAS_CV2:
                img = cv2.imread(img_path)
                if img is None:
                    continue
                h, w = img.shape[:2]
                items = read_yolo_labels(lp, w, h)
                for cls, x1, y1, x2, y2 in items:
                    if cls not in target_classes:
                        continue
                    crop = img[y1:y2, x1:x2]
                    if crop is None or crop.size == 0:
                        continue
                    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                    resized = cv2.resize(gray, IMG_SIZE)
                    feat = resized.flatten().astype(np.float32) / 255.0
                    X.append(feat)
                    y.append(0 if cls == 0 else 1)
            else:
                pil = Image.open(img_path).convert('RGB')
                w, h = pil.size
                items = read_yolo_labels(lp, w, h)
                for cls, x1, y1, x2, y2 in items:
                    if cls not in target_classes:
                        continue
                    # crop using PIL box (left, upper, right, lower)
                    crop_pil = pil.crop((x1, y1, x2, y2)).convert('L')
                    crop_pil = crop_pil.resize(IMG_SIZE)
                    feat = np.asarray(crop_pil).astype(np.float32).flatten() / 255.0
                    X.append(feat)
                    y.append(0 if cls == 0 else 1)
        except Exception:
            # skip problematic images
            continue
    if len(X) == 0:
        raise RuntimeError('No training instances found. Check dataset layout and classes (0/1).')
    return np.vstack(X), np.array(y)


def ensure_models_dir():
    models_dir = os.path.join(ROOT, 'models')
    os.makedirs(models_dir, exist_ok=True)


def main():
    print('Loading training instances...')
    X_train, y_train = extract_instances(TRAIN_IMG_DIR, TRAIN_LABEL_DIR)
    print('Loading validation instances...')
    X_val, y_val = extract_instances(VAL_IMG_DIR, VAL_LABEL_DIR)

    print('Scaling features...')
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)

    print('Training LinearSVC...')
    clf = LinearSVC(max_iter=10000)
    clf.fit(X_train_s, y_train)

    print('Evaluating...')
    y_pred = clf.predict(X_val_s)
    acc = accuracy_score(y_val, y_pred)
    cm = confusion_matrix(y_val, y_pred)
    print(f'Validation accuracy: {acc:.4f}')
    print('Confusion matrix:')
    print(cm)
    print('Classification report:')
    print(classification_report(y_val, y_pred, target_names=['helmet','no_helmet']))

    ensure_models_dir()
    print(f'Saving model to {MODEL_OUT} ...')
    joblib.dump({'scaler': scaler, 'clf': clf}, MODEL_OUT)
    print('Done.')


if __name__ == '__main__':
    main()
