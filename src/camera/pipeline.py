import cv2
import numpy as np
import time
import os
from ..detectors.helmet_detector_impl import HelmetDetector


class CameraPipeline:
    def __init__(self, camera_index=0):
        self.camera_index = camera_index
        self.cap = cv2.VideoCapture(self.camera_index)
        self.detector = HelmetDetector()

    def start(self):
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            detections = self.detector.detect(frame)
            self.visualize_detections(frame, detections)

            cv2.imshow('Helmet Detection', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        self.cap.release()
        cv2.destroyAllWindows()

    def visualize_detections(self, frame, detections):
        for detection in detections:
            x, y, w, h = detection['bbox']
            label = detection.get('label', 'obj')
            confidence = detection.get('confidence', 0.0)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f'{label}: {confidence:.2f}', (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)


class VideoCamera:
    """Simple camera wrapper used by `src.app` for MJPEG streaming.

    get_frame() -> returns JPEG bytes (b'...') or None.
    """

    def __init__(self, camera_index=0):
        self.cap = cv2.VideoCapture(camera_index)
        self.detector = HelmetDetector()
        import threading
        self.lock = threading.Lock()
        self.latest_detections = []
        # storage paths for saved images
        self.storage_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'stored_images'))
        self.helmet_dir = os.path.join(self.storage_root, 'helmet')
        self.no_helmet_dir = os.path.join(self.storage_root, 'no_helmet')
        os.makedirs(self.helmet_dir, exist_ok=True)
        os.makedirs(self.no_helmet_dir, exist_ok=True)
        # per-label cooldown to avoid saving too many frames (seconds)
        self._last_saved = {'helmet': 0.0, 'no_helmet': 0.0}
        self._save_cooldown = 1.0

    def get_frame(self):
        if not self.cap.isOpened():
            # return a blank image encoded as JPEG
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            ret2, jpeg = cv2.imencode('.jpg', blank)
            return jpeg.tobytes() if ret2 else None
        ret, frame = self.cap.read()
        if not ret:
            return None

        # run detection and annotate frame
        detections = self.detector.detect(frame)
        with self.lock:
            self.latest_detections = detections
        for d in detections:
            x, y, w, h = d['bbox']
            label = d.get('label', 'obj')
            conf = d.get('confidence', 0.0)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"{label} {conf:.2f}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # maybe save annotated frame to disk depending on detections
        try:
            self._maybe_save(frame, detections)
        except Exception:
            # don't let saving break the stream
            pass

        # encode as JPEG
        ret2, jpeg = cv2.imencode('.jpg', frame)
        if not ret2:
            return None
        return jpeg.tobytes()

    def release(self):
        try:
            self.cap.release()
        except Exception:
            pass

    def get_latest(self):
        with self.lock:
            # return a shallow copy safe to jsonify
            return list(self.latest_detections)

    def _maybe_save(self, frame, detections):
        """Save the annotated frame into stored_images/<label>/ if a detection
        of that label exists and cooldown has passed.
        """
        if not detections:
            return
        now = time.time()
        labels = {d.get('label') for d in detections}
        # prefer helmet over no_helmet when both present
        if 'helmet' in labels:
            label = 'helmet'
            out_dir = self.helmet_dir
        elif 'no_helmet' in labels:
            label = 'no_helmet'
            out_dir = self.no_helmet_dir
        else:
            # other labels ignored
            return

        if now - self._last_saved.get(label, 0.0) < self._save_cooldown:
            return

        fname = f"{label}_{int(now)}_{int(now % 1000)}.jpg"
        path = os.path.join(out_dir, fname)
        # use cv2.imwrite to save BGR frame
        try:
            cv2.imwrite(path, frame)
            self._last_saved[label] = now
        except Exception:
            pass