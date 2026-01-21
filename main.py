import cv2
import time
from ultralytics import YOLO
import os

# Load model
model = YOLO("models/ppe_v2.pt")



# Open camera
RTSP_URL = "rtsp://aditya:lloyds%40123@172.16.4.233:554/Streaming/Channels/102?transport=tcp"
cap = cv2.VideoCapture(RTSP_URL)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)


if not cap.isOpened():
    print("❌ Camera not accessible")
    exit()

# Create violations folder if not exists
if not os.path.exists("violations"):
    os.makedirs("violations")

last_capture_time = 0
COOLDOWN_SECONDS = 10

print("✅ PPE system running... Press Q to stop")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.5)
    detections = results[0].boxes.data

    for det in detections:
        x1, y1, x2, y2, conf, cls = detections
        label = model.names[int(cls)]

        if label == "person":
            x1, y1, x2, y2,cls = map(int, [x1, y1, x2, y2, cls])

            current_time = time.time()

            if current_time - last_capture_time > COOLDOWN_SECONDS:
                crop = frame[y1:y2, x1:x2]

                timestamp = time.strftime("%Y%m%d_%H%M%S")
                filename = f"violations/violation_{timestamp}.jpg"

                cv2.imwrite(filename, crop)
                last_capture_time = current_time

                print(f"🚨 PPE VIOLATION CAPTURED → {filename}")

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(
                frame,
                "PPE VIOLATION",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

    cv2.imshow("Factory PPE Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
