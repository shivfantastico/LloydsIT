import cv2
import time

RTSP_URL = "rtsp://aditya:lloyds%40123@192.168.2.173:554/Streaming/Channels/101?transport=tcp"

cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)
time.sleep(2)

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ No frame")
        time.sleep(0.2)
        continue

    cv2.imshow("RTSP TEST", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
