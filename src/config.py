# Configuration settings for the helmet surveillance system

# Model parameters
MODEL_PATH = "models/exported/helmet_detection_model.h5"
CONFIDENCE_THRESHOLD = 0.5
NMS_THRESHOLD = 0.4

# Input/Output paths
RAW_VIDEO_PATH = "data/raw/"
PROCESSED_VIDEO_PATH = "data/processed/"
ANNOTATIONS_PATH = "data/annotations/"

# Camera settings
CAMERA_INDEX = 0  # Default camera index
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Logging settings
LOGGING_LEVEL = "INFO"
LOGGING_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"