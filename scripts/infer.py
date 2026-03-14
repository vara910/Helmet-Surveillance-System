import cv2
import numpy as np
from src.detectors.helmet_detector import HelmetDetector
from src.camera.pipeline import CameraPipeline
from src.utils.visualization import visualize_detections
from src.config import Config

def main():
    # Load configuration
    config = Config()

    # Initialize the helmet detector
    helmet_detector = HelmetDetector(model_path=config.model_path)

    # Start the camera pipeline
    camera_pipeline = CameraPipeline(source=config.camera_source)

    while True:
        # Capture frame from the camera
        frame = camera_pipeline.get_frame()

        if frame is None:
            break

        # Preprocess the frame
        preprocessed_frame = helmet_detector.preprocess(frame)

        # Run inference
        detections = helmet_detector.detect(preprocessed_frame)

        # Visualize the results
        output_frame = visualize_detections(frame, detections)

        # Display the output frame
        cv2.imshow("Helmet Detection", output_frame)

        # Exit on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release resources
    camera_pipeline.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()