def non_max_suppression(boxes, scores, threshold):
    if len(boxes) == 0:
        return []

    # Convert boxes to float
    boxes = boxes.astype(float)
    pick = []

    # Get the coordinates of the bounding boxes
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    # Compute the area of the bounding boxes
    area = (x2 - x1 + 1) * (y2 - y1 + 1)

    # Sort the scores in descending order
    idxs = np.argsort(scores)[::-1]

    while len(idxs) > 0:
        # Grab the last index in the indexes list
        last = len(idxs) - 1
        i = idxs[last]
        pick.append(i)

        # Find the intersection areas
        xx1 = np.maximum(x1[i], x1[idxs[:last]])
        yy1 = np.maximum(y1[i], y1[idxs[:last]])
        xx2 = np.minimum(x2[i], x2[idxs[:last]])
        yy2 = np.minimum(y2[i], y2[idxs[:last]])

        w = np.maximum(0, xx2 - xx1 + 1)
        h = np.maximum(0, yy2 - yy1 + 1)
        inter_area = w * h

        # Compute the ratio of overlap
        overlap = inter_area / (area[i] + area[idxs[:last]] - inter_area)

        # Delete all indexes from the index list that have
        # a high overlap
        idxs = np.delete(idxs, np.concatenate(([last],
            np.where(overlap > threshold)[0])))

    return boxes[pick].astype("int")

def filter_detections(detections, confidence_threshold):
    filtered_detections = []
    for detection in detections:
        if detection['confidence'] >= confidence_threshold:
            filtered_detections.append(detection)
    return filtered_detections