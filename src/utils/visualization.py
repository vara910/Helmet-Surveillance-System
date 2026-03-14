def draw_bounding_boxes(frame, detections):
    for detection in detections:
        x1, y1, x2, y2, confidence, label = detection
        color = (0, 255, 0)  # Green color for bounding box
        frame = cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = f"{label}: {confidence:.2f}"
        frame = cv2.putText(frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return frame

def visualize_detections(frame, detections):
    return draw_bounding_boxes(frame, detections)