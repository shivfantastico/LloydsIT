import cv2
import time
import os
from ultralytics import YOLO
from config import CAMERAS

# Load pretrained YOLO for person detection
model = YOLO("yolov8n.pt")

last_capture_time = {}

# Create folders
for cam in CAMERAS:
    os.makedirs(CAMERAS[cam]["save_dir"], exist_ok=True)
    last_capture_time[cam] = 0

# Open cameras
caps = {
    cam: cv2.VideoCapture(CAMERAS[cam]["rtsp"])
    for cam in CAMERAS
}

print("🚀 Auto capture started (Press Q to stop)")

while True:
    for cam, cap in caps.items():
        ret, frame = cap.read()
        if not ret:
            continue

        # Detect person
        results = model(frame, conf=0.3)
        boxes = results[0].boxes

        # If any person detected
        if boxes is not None and len(boxes) > 0:
            now = time.time()
            if now - last_capture_time[cam] > CAMERAS[cam]["cooldown"]:
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                filename = f"{CAMERAS[cam]['save_dir']}/{cam}_{timestamp}.jpg"
                cv2.imwrite(filename, frame)
                print(f"📸 Captured from {cam}: {filename}")
                last_capture_time[cam] = now

        cv2.imshow(cam, frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Cleanup
for cap in caps.values():
    cap.release()

cv2.destroyAllWindows()
print("🛑 Auto capture stopped")
