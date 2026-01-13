import cv2
import numpy as np

# Load pre-trained MobileNet SSD model
net = cv2.dnn.readNetFromCaffe("MobileNetSSD_deploy.prototxt", "MobileNetSSD_deploy.caffemodel")

# Classes the model can detect
classes = ["background", "aeroplane", "bicycle", "bird", "boat",
           "bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
           "dog", "horse", "motorbike", "person", "pottedplant",
           "sheep", "sofa", "train", "tvmonitor"]

# Create video capture
cap = cv2.VideoCapture(0)

# Make resizable window
cv2.namedWindow("Object Detection", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Object Detection", 800, 800)

# Setup tracker
def create_tracker():
    return cv2.TrackerCSRT_create()

tracker = None
tracking = False
track_box = None

while True:
    ret, frame = cap.read()
    if not ret:
        break
    h, w = frame.shape[:2]

    # If we are tracking a car
    if tracking and tracker is not None:
        success, box = tracker.update(frame)
        if success:
            (x, y, w_box, h_box) = [int(v) for v in box]
            cv2.rectangle(frame, (x, y), (x + w_box, y + h_box), (255, 0, 0), 2)
            cv2.putText(frame, "Locked Car", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        else:
            tracking = False  # Lost tracking
            tracker = None

    # Perform object detection
    blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)),
                                 0.007843, (300, 300), 127.5)
    net.setInput(blob)
    detections = net.forward()

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > 0.5:
            idx = int(detections[0, 0, i, 1])
            label = classes[idx]
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")

            # Draw all objects
            cv2.rectangle(frame, (startX, startY), (endX, endY), (0, 255, 0), 2)
            cv2.putText(frame, f"{label}: {confidence:.2f}", (startX, startY - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # Lock onto the first detected car if not already tracking
            if label == "car" and not tracking:
                bbox = (startX, startY, endX - startX, endY - startY)
                tracker = create_tracker()
                tracker.init(frame, bbox)
                tracking = True

    # Display
    cv2.imshow("Object Detection", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('r'):
        # Reset lock-on
        tracking = False
        tracker = None

cap.release()
cv2.destroyAllWindows()
