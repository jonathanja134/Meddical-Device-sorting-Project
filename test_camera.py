import cv2
import numpy as np
from ultralytics import YOLO

# -----------------------
# Configuration
# -----------------------
model_path = 'Train_YOLO_Models/my_model.pt'  # Your trained model
min_conf = 0.5       # Minimum confidence threshold
camera_idx = 0       # Default webcam (change if multiple cameras)
display_res = (640, 480)  # Resize display window
record = False       # Set True to record video
record_name = 'output.avi'

# -----------------------
# Load of the YOLO model
# -----------------------
print(f'Loading YOLO model: {model_path}')
model = YOLO(model_path)
labels = model.names
print(f'Labels: {labels}')

# -----------------------
# Initialization of the  camera
# -----------------------
cap = cv2.VideoCapture(camera_idx)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, display_res[0])
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, display_res[1])

# Optional: initialize video writer
if record:
    fourcc = cv2.VideoWriter_fourcc(*'MJPG')
    out = cv2.VideoWriter(record_name, fourcc, 20, display_res)

# Colors for bounding boxes
bbox_colors = [(164,120,87), (68,148,228), (93,97,209), (178,182,133),
               (88,159,106), (96,202,231), (159,124,168), (169,162,241),
               (98,118,150), (172,176,184)]

print("Starting real-time detection. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame. Exiting...")
        break

    # Run YOLO inference
    results = model(frame, verbose=False)
    detections = results[0].boxes if results and len(results) > 0 else []

    # Draw detections
    object_count = 0
    for det in detections:
        conf = float(det.conf.cpu().numpy())
        if conf < min_conf:
            continue

        cls_id = int(det.cls.cpu().numpy())
        xyxy = det.xyxy.cpu().numpy().astype(int).squeeze()
        xmin, ymin, xmax, ymax = xyxy
        color = bbox_colors[cls_id % len(bbox_colors)]
        label = f'{labels[cls_id]}: {int(conf*100)}%'

        cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), color, 2)
        cv2.putText(frame, label, (xmin, ymin-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,0), 2)
        object_count += 1

    # Display info
    cv2.putText(frame, f'Objects: {object_count}', (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

    # Show deliitation of the frame
    cv2.imshow("YOLO Webcam Detection", frame)
    if record:
        out.write(frame)

    # Quit by pressing the letter 'q'
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

# Release everything
cap.release() 
if record:
    out.release()
cv2.destroyAllWindows()
print("Exited cleanly.")
