import argparse
import cv2
import os
import numpy as np
from src.models.model import HelmetDetectionModel
from src.utils.io import load_video
from src.utils.visualization import visualize_detections

def evaluate_model(model, video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: Could not open video.")
        return

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Preprocess the frame
        input_frame = preprocess_frame(frame)

        # Perform detection
        detections = model.predict(input_frame)

        # Visualize the results
        output_frame = visualize_detections(frame, detections)
        cv2.imshow('Helmet Detection', output_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

def preprocess_frame(frame):
    # Resize and normalize the frame
    frame_resized = cv2.resize(frame, (224, 224))  # Example size
    frame_normalized = frame_resized / 255.0  # Normalize to [0, 1]
    return np.expand_dims(frame_normalized, axis=0)  # Add batch dimension

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Evaluate Helmet Detection Model')
    parser.add_argument('--video', type=str, required=True, help='Path to the video file for evaluation')
    args = parser.parse_args()

    # Load the trained model
    model = HelmetDetectionModel()
    model.load_weights(os.path.join('models', 'exported', 'helmet_detection_model.h5'))

    evaluate_model(model, args.video)