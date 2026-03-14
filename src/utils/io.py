def load_image(image_path):
    """Load an image from the specified path."""
    import cv2
    image = cv2.imread(image_path)
    return image

def save_image(image, save_path):
    """Save an image to the specified path."""
    import cv2
    cv2.imwrite(save_path, image)

def load_video(video_path):
    """Load a video from the specified path."""
    import cv2
    video = cv2.VideoCapture(video_path)
    return video

def save_video(video, save_path):
    """Save a video to the specified path."""
    import cv2
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(save_path, fourcc, 30.0, (int(video.get(3)), int(video.get(4))))
    return out

def release_resources(video_capture, video_writer=None):
    """Release video capture and writer resources."""
    video_capture.release()
    if video_writer:
        video_writer.release()