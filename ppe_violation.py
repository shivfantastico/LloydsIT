import cv2
import time
import os
from datetime import datetime
from ultralytics import YOLO

# ================= CONFIG =================
RTSP_URL = "rtsp://aditya:lloyds%40123@192.168.2.173:554/Streaming/Channels/101?transport=tcp"
MODEL_PATH = "models/ppe_latest.pt"

CONF_THRESHOLD = 0.35
PERSON_CONF_MIN = 0.4

INFERENCE_INTERVAL = 1.0        # YOLO inference interval (sec)
PERSON_TIMEOUT = 3.0            # Remove person if not seen for this long
COOLDOWN_SECONDS = 6            # Image save cooldown

PERSON_ID = 0
HELMET_ID = 1
JACKET_ID = 2

SAVE_DIR = "violations"
os.makedirs(SAVE_DIR, exist_ok=True)

# ================= INIT =================
print("🚀 PPE Violation System Started (Press Q to quit)")

model = YOLO(MODEL_PATH)
cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
time.sleep(2)

last_infer_time = 0
last_saved_time = 0

# Persistent person storage
tracked_persons = {}
next_person_id = 1

cv2.namedWindow("PPE MONITOR", cv2.WINDOW_NORMAL)

# ================= HELPERS =================
def inside_region(person, item, region):
    px1, py1, px2, py2 = person
    ix1, iy1, ix2, iy2 = item
    ph = py2 - py1

    if region == "upper":   # helmet zone
        ry1, ry2 = py1, py1 + 0.35 * ph
    else:                   # jacket zone
        ry1, ry2 = py1 + 0.25 * ph, py1 + 0.85 * ph

    cx, cy = (ix1 + ix2) / 2, (iy1 + iy2) / 2
    return px1 <= cx <= px2 and ry1 <= cy <= ry2


def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0:
        return 0.0

    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return inter / float(areaA + areaB - inter)

# ================= MAIN LOOP =================
while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        time.sleep(0.05)
        continue

    now = time.time()

    # ---------------- YOLO INFERENCE ----------------
    if now - last_infer_time >= INFERENCE_INTERVAL:
        results = model(frame, conf=CONF_THRESHOLD, imgsz=640, verbose=False)[0]

        persons, helmets, jackets = [], [], []

        for box in results.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            if cls == PERSON_ID and conf >= PERSON_CONF_MIN:
                persons.append((x1, y1, x2, y2))
            elif cls == HELMET_ID:
                helmets.append((x1, y1, x2, y2))
            elif cls == JACKET_ID:
                jackets.append((x1, y1, x2, y2))

        # -------- MATCH PERSONS USING IOU --------
        for p in persons:
            has_helmet = any(inside_region(p, h, "upper") for h in helmets)
            has_jacket = any(inside_region(p, j, "middle") for j in jackets)

            status = "OK" if (has_helmet and has_jacket) else "VIOLATION"
            matched = False

            for pid, pdata in tracked_persons.items():
                if iou(pdata["box"], p) > 0.4:
                    pdata["box"] = p
                    pdata["status"] = status
                    pdata["last_seen"] = now
                    matched = True
                    break

            if not matched:
                tracked_persons[next_person_id] = {
                    "box": p,
                    "status": status,
                    "last_seen": now
                }
                next_person_id += 1

        last_infer_time = now

    # -------- REMOVE PERSONS WHO LEFT --------
    tracked_persons = {
        pid: pdata for pid, pdata in tracked_persons.items()
        if now - pdata["last_seen"] <= PERSON_TIMEOUT
    }

    # ---------------- DRAW EVERY FRAME ----------------
    for pdata in tracked_persons.values():
        x1, y1, x2, y2 = pdata["box"]
        status = pdata["status"]

        if status == "VIOLATION":
            color = (0, 0, 255)
            label = "PPE VIOLATION"

            if now - last_saved_time > COOLDOWN_SECONDS:
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                cv2.imwrite(os.path.join(SAVE_DIR, f"violation_{ts}.jpg"), frame)
                last_saved_time = now
        else:
            color = (0, 255, 0)
            label = "PPE OK"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
        cv2.putText(
            frame,
            label,
            (x1, y1 - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            color,
            2
        )

    # ---------------- DISPLAY ----------------
    cv2.imshow("PPE MONITOR", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
print("🛑 PPE Violation System Stopped")
