def resize_frame(frame, width, height):
    return cv2.resize(frame, (width, height))

def normalize_frame(frame):
    return frame / 255.0

def augment_data(frame):
    # Example augmentation: flipping the frame horizontally
    return cv2.flip(frame, 1)

def preprocess_frame(frame, width, height):
    frame = resize_frame(frame, width, height)
    frame = normalize_frame(frame)
    frame = augment_data(frame)
    return frame