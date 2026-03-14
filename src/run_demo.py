import argparse
import cv2
import numpy as np
import os
from detectors.helmet_detector_impl import HelmetDetector
import time


def _save_demo_frame(frame, detections):
    # store images under stored_images/demo/<label>/
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'stored_images', 'demo'))
    helmet_dir = os.path.join(root, 'helmet')
    no_helmet_dir = os.path.join(root, 'no_helmet')
    os.makedirs(helmet_dir, exist_ok=True)
    os.makedirs(no_helmet_dir, exist_ok=True)

    labels = {d.get('label') for d in detections}
    now = int(time.time())
    if 'helmet' in labels:
        path = os.path.join(helmet_dir, f'helmet_{now}.jpg')
        cv2.imwrite(path, frame)
    elif 'no_helmet' in labels:
        path = os.path.join(no_helmet_dir, f'no_helmet_{now}.jpg')
        cv2.imwrite(path, frame)


def make_sample_images(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    # Create a sample with helmet (yellow rectangle above head)
    img = np.zeros((300, 200, 3), dtype=np.uint8) + 30
    # Draw head (circle)
    cv2.circle(img, (100, 160), 40, (200, 180, 160), -1)
    # Draw helmet (yellow rectangle)
    cv2.rectangle(img, (60, 100), (140, 130), (0, 215, 255), -1)
    path_with = os.path.join(out_dir, 'sample_with_helmet.jpg')
    cv2.imwrite(path_with, img)

    # Create a sample without helmet
    img2 = np.zeros((300, 200, 3), dtype=np.uint8) + 30
    cv2.circle(img2, (100, 160), 40, (200, 180, 160), -1)
    path_without = os.path.join(out_dir, 'sample_without_helmet.jpg')
    cv2.imwrite(path_without, img2)
    return path_with, path_without


def print_detections(dets):
    if not dets:
        print('No detections')
        return
    for d in dets:
        print(f"label={d.get('label')} bbox={d.get('bbox')} conf={d.get('confidence'):.2f}")


def run_on_image(detector, img_path, show=False):
    img = cv2.imread(img_path)
    if img is None:
        print(f'Failed to load image: {img_path}')
        return
    dets = detector.detect(img)
    print(f'Results for {img_path}:')
    print_detections(dets)
    # save annotated frame for records
    if dets:
        # annotate copy
        ann = img.copy()
        for d in dets:
            x, y, w, h = d['bbox']
            label = d['label']
            conf = d['confidence']
            cv2.rectangle(ann, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(ann, f"{label} {conf:.2f}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        _save_demo_frame(ann, dets)
    if show:
        for d in dets:
            x, y, w, h = d['bbox']
            label = d['label']
            conf = d['confidence']
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(img, f"{label} {conf:.2f}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        cv2.imshow('demo', img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run_on_camera(detector, camera_index=0, frames=100):
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print('Failed to open camera')
        return
    count = 0
    while count < frames:
        ret, frame = cap.read()
        if not ret:
            break
        dets = detector.detect(frame)
        print(f'Frame {count}:')
        print_detections(dets)
        # draw
        for d in dets:
            x, y, w, h = d['bbox']
            label = d['label']
            conf = d['confidence']
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"{label} {conf:.2f}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        cv2.imshow('camera', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        count += 1
    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', default='sample', help='image path, "camera" or "sample"')
    parser.add_argument('--show', action='store_true', help='Show annotated image/windows')
    args = parser.parse_args()

    detector = HelmetDetector()

    if args.source == 'sample':
        out_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'demo')
        out_dir = os.path.abspath(out_dir)
        p_with, p_without = make_sample_images(out_dir)
        run_on_image(detector, p_with, show=args.show)
        run_on_image(detector, p_without, show=args.show)
    elif args.source == 'camera':
        run_on_camera(detector)
    else:
        run_on_image(detector, args.source, show=args.show)


if __name__ == '__main__':
    main()
