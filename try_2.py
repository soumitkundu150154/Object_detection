import cv2
import numpy as np
import uuid
import os

# Create output folder for bottle images
os.makedirs("detected_bottles", exist_ok=True)

# Load pre-trained model
net = cv2.dnn.readNetFromCaffe("MobileNetSSD_deploy.prototxt", "MobileNetSSD_deploy.caffemodel")

classes = ["background", "aeroplane", "bicycle", "bird", "boat",
           "bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
           "dog", "horse", "motorbike", "person", "pottedplant",
           "sheep", "sofa", "train", "tvmonitor"]

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 0.007843, (300, 300), 127.5)
    net.setInput(blob)
    detections = net.forward()

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > 0.5:
            idx = int(detections[0, 0, i, 1])

            # Only proceed if detected class is bottle
            if classes[idx] == "bottle":
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (startX, startY, endX, endY) = box.astype("int")

                # Draw rectangle
                label = f"{classes[idx]}: {confidence:.2f}"
                cv2.rectangle(frame, (startX, startY), (endX, endY), (255, 0, 0), 2)
                cv2.putText(frame, label, (startX, startY - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

                # Save bottle region
                bottle_crop = frame[startY:endY, startX:endX]
                filename = f"detected_bottles/bottle_{uuid.uuid4().hex[:8]}.jpg"
                cv2.imwrite(filename, bottle_crop)

                # Placeholder: add bottle-type classifier here
                # bottle_type = classify_bottle_type(bottle_crop)
                # print("Bottle type:", bottle_type)

    cv2.imshow("Bottle Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
