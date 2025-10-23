import cv2
import numpy as np
from ultralytics import YOLO

# -------------------------
# CONFIG
# -------------------------
VIDEO_PATH = "pingpong_whiteball.mp4"  # <- change to your mp4
YOLO_MODEL = "yolov8n.pt"
USE_GPU = True
# -------------------------

# Load YOLOv8 model
model = YOLO(YOLO_MODEL)

# Video capture
cap = cv2.VideoCapture("/home/kirtan/mujoco_env/pingpong_robot/balltracking/pingpongfpv1.mp4")
if not cap.isOpened():
    print("Error: could not open video:", VIDEO_PATH)
    exit()

# Configure blob detector for bright circular blobs
params = cv2.SimpleBlobDetector_Params()
params.filterByColor = True
params.blobColor = 255   # white blobs
params.filterByArea = True
params.minArea = 20      # adjust depending on resolution
params.maxArea = 2000
params.filterByCircularity = True
params.minCircularity = 0.6
params.filterByConvexity = True
params.minConvexity = 0.7
params.filterByInertia = True
params.minInertiaRatio = 0.3
blob_detector = cv2.SimpleBlobDetector_create(params)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 360))
    out_frame = frame.copy()

    # -------------------------
    # 1. WHITE BALL BLOB DETECTION
    # -------------------------
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    keypoints = blob_detector.detect(gray)

    for kp in keypoints:
        x, y = int(kp.pt[0]), int(kp.pt[1])
        r = int(kp.size / 2)
        cv2.circle(out_frame, (x, y), r, (0, 255, 0), 2)
        cv2.putText(out_frame, f"Blob: ({x},{y})", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # -------------------------
    # 2. YOLOv8 DETECTION
    # -------------------------
    results = model.predict(frame, imgsz=640, device=0 if USE_GPU else "cpu", verbose=False)
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            if conf > 0.5:
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                cv2.rectangle(out_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(out_frame, f"YOLO: ({cx},{cy}) {conf:.2f}",
                            (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 0, 255), 2)

    # -------------------------
    # DISPLAY
    # -------------------------
    cv2.imshow("Ball Detection (Green=Blob, Red=YOLO)", out_frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
        break

cap.release()
cv2.destroyAllWindows()
