"""
traffic_iot_monitor.py

Mục tiêu:
 - Kết hợp video (camera) + IoT (MQTT) để phát hiện sớm rủi ro tại giao lộ.
 - Phát hiện phương tiện bằng YOLOv8, track bằng centroid-tracker đơn giản.
 - Kết hợp dữ liệu cảm biến (ví dụ loop detector, radar, pedestrian button) để nâng cao cảnh báo.
 - Ghi log events (CSV + JSON), lưu ảnh crop sự kiện.

Cài đặt:
pip install ultralytics opencv-python numpy pandas paho-mqtt tqdm

Chạy:
python traffic_iot_monitor.py --video /path/to/video.mp4 --simulate-iot
python traffic_iot_monitor.py --video /path/to/video.mp4 --mqtt-broker 192.168.1.100 --mqtt-port 1883

Ghi chú:
 - Túy chỉnh ROI_POINTS, DIST_THRESHOLD, LOITER_FRAMES ở phần cấu hình.
 - Nếu không có MQTT, bật --simulate-iot để mô phỏng cảm biến.
"""

import argparse
import time
import math
import json
import os
import random
from collections import deque, OrderedDict
import csv
from threading import Thread, Event

import numpy as np
import cv2
import pandas as pd
from tqdm import tqdm

# ultralytics
from ultralytics import YOLO

# MQTT client
import paho.mqtt.client as mqtt

# -----------------------------
# CẤU HÌNH (chỉnh theo camera + hiện trường)
# -----------------------------
MODEL_PATH = "yolov8n.pt"   # nếu không có sẽ tải tự động
CONF_THRESHOLD = 0.35
VEHICLE_CLASSES = {"car","motorcycle","bus","truck","bicycle","truck"}  # các lớp quan tâm
ROI_POINTS = [(400,250),(1100,250),(1200,700),(300,700)]  # ví dụ polygon ROI, chỉnh theo frame
DIST_THRESHOLD = 80         # pixel distance -> near-miss threshold (tùy camera)
LOITER_FRAMES = 60          # frame liên tiếp trong ROI => nghi dừng/loiter
MAX_DISAPPEARED = 30
LOG_CSV = "events_log.csv"
LOG_JSON = "events_log.json"
CROPS_DIR = "event_crops"
SAVE_CROP = True
# -----------------------------

os.makedirs(CROPS_DIR, exist_ok=True)

# centroid tracker (như trước)
class CentroidTracker:
    def __init__(self, max_disappeared=MAX_DISAPPEARED):
        self.nextObjectID = 0
        self.objects = OrderedDict()
        self.bboxes = OrderedDict()
        self.disappeared = OrderedDict()
        self.frames_in_roi = OrderedDict()
        self.trajectories = OrderedDict()
        self.max_disappeared = max_disappeared

    def register(self, centroid, bbox):
        oid = self.nextObjectID
        self.objects[oid] = centroid
        self.bboxes[oid] = bbox
        self.disappeared[oid] = 0
        self.frames_in_roi[oid] = 0
        self.trajectories[oid] = deque(maxlen=30)
        self.trajectories[oid].append(centroid)
        self.nextObjectID += 1

    def deregister(self, oid):
        for d in (self.objects, self.bboxes, self.disappeared, self.frames_in_roi, self.trajectories):
            if oid in d: del d[oid]

    def update(self, rects):
        if len(rects) == 0:
            for oid in list(self.disappeared.keys()):
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_disappeared:
                    self.deregister(oid)
            return self.objects

        inputCentroids = []
        for (x1,y1,x2,y2) in rects:
            cX = int((x1+x2)/2.0)
            cY = int((y1+y2)/2.0)
            inputCentroids.append((cX,cY))

        if len(self.objects) == 0:
            for i,cent in enumerate(inputCentroids):
                self.register(cent, rects[i])
        else:
            objectIDs = list(self.objects.keys())
            objectCentroids = list(self.objects.values())

            D = np.linalg.norm(np.array(objectCentroids)[:,None] - np.array(inputCentroids)[None,:], axis=2)
            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            usedRows = set(); usedCols=set()
            for (row,col) in zip(rows, cols):
                if row in usedRows or col in usedCols:
                    continue
                if D[row,col] > 200:
                    continue
                oid = objectIDs[row]
                self.objects[oid] = inputCentroids[col]
                self.bboxes[oid] = rects[col]
                self.disappeared[oid] = 0
                self.trajectories[oid].append(inputCentroids[col])
                usedRows.add(row); usedCols.add(col)

            unusedRows = set(range(D.shape[0])).difference(usedRows)
            for row in unusedRows:
                oid = objectIDs[row]
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_disappeared:
                    self.deregister(oid)

            unusedCols = set(range(D.shape[1])).difference(usedCols)
            for col in unusedCols:
                self.register(inputCentroids[col], rects[col])
        return self.objects

# utils
def point_in_poly(pt, poly):
    return cv2.pointPolygonTest(np.array(poly, np.int32), pt, False) >= 0

def euclid(a,b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

def log_event_csv(row):
    file_exists = os.path.isfile(LOG_CSV)
    with open(LOG_CSV, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(['timestamp','frame','event_type','details'])
        writer.writerow([row.get('timestamp'), row.get('frame'), row.get('event_type'), json.dumps(row.get('details',{}), ensure_ascii=False)])

# append to json array
def log_event_json(entry):
    all_entries = []
    if os.path.isfile(LOG_JSON):
        try:
            with open(LOG_JSON,'r',encoding='utf-8') as f:
                all_entries = json.load(f)
        except:
            all_entries = []
    all_entries.append(entry)
    with open(LOG_JSON,'w',encoding='utf-8') as f:
        json.dump(all_entries, f, ensure_ascii=False, indent=2)

# MQTT handling
class IoTState:
    def __init__(self):
        self.data = {}  # latest sensor readings, keyed by topic/device
        self.lock = None

    def update(self, topic, payload):
        # payload expected JSON or simple string
        try:
            v = json.loads(payload)
        except:
            v = payload
        self.data[topic] = {'value': v, 'time': time.time()}

iot_state = IoTState()

def on_mqtt_connect(client, userdata, flags, rc):
    print("[MQTT] Connected with result code", rc)
    # subscribe to wildcard topics used in your infra, example:
    client.subscribe("sensors/+/state")
    client.subscribe("sensors/+/speed")
    print("[MQTT] Subscribed to sensors/+/state and sensors/+/speed")

def on_mqtt_message(client, userdata, msg):
    topic = msg.topic
    payload = msg.payload.decode('utf-8', errors='ignore')
    print(f"[MQTT] {topic} -> {payload}")
    iot_state.update(topic, payload)

def start_mqtt_thread(broker, port, username=None, password=None, stop_event=None):
    client = mqtt.Client()
    if username and password:
        client.username_pw_set(username, password)
    client.on_connect = on_mqtt_connect
    client.on_message = on_mqtt_message
    client.connect(broker, port, 60)
    thr = Thread(target=client.loop_forever, daemon=True)
    thr.start()
    return client

# Simulation of IoT if no broker
def simulate_iot_loop(stop_event, freq=3.0):
    topics = ["sensors/loop1/state", "sensors/radar1/speed", "sensors/pedbutton/state"]
    while not stop_event.is_set():
        t = random.choice(topics)
        if "loop" in t:
            payload = json.dumps({"occupied": random.choice([True, False]), "count": random.randint(0,5)})
        elif "radar" in t:
            payload = json.dumps({"speed_kmh": random.randint(5,80)})
        else:
            payload = json.dumps({"pressed": random.choice([True, False])})
        print("[SIM IoT] publishing ->", t, payload)
        iot_state.update(t, payload)
        time.sleep(freq + random.random()*2.0)

# main processing
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', default=None, help='path to video file or camera index')
    parser.add_argument('--mqtt-broker', default=None, help='MQTT broker host')
    parser.add_argument('--mqtt-port', type=int, default=1883)
    parser.add_argument('--simulate-iot', action='store_true', help='simulate IoT messages locally')
    parser.add_argument('--model', default=MODEL_PATH, help='YOLO model path')
    parser.add_argument('--conf', type=float, default=CONF_THRESHOLD)
    args = parser.parse_args()

    # Load YOLO
    print("[INFO] Loading YOLO model:", args.model)
    model = YOLO(args.model)

    # Open video/camera
    if args.video is None:
        cap = cv2.VideoCapture(0)
    else:
        # if numeric string -> camera index
        try:
            idx = int(args.video)
            cap = cv2.VideoCapture(idx)
        except:
            cap = cv2.VideoCapture(args.video)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    print(f"[INFO] Video opened: {width}x{height} @ {fps:.2f}fps")

    # Start MQTT if requested
    stop_event = Event()
    mqtt_client = None
    if args.mqtt_broker:
        print("[INFO] Starting MQTT client ->", args.mqtt_broker)
        mqtt_client = start_mqtt_thread(args.mqtt_broker, args.mqtt_port)
    if args.simulate_iot:
        print("[INFO] Starting simulated IoT thread")
        sim_thread = Thread(target=simulate_iot_loop, args=(stop_event,), daemon=True)
        sim_thread.start()

    tracker = CentroidTracker()
    frame_no = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[INFO] End of video/stream.")
                break
            frame_no += 1

            # YOLO inference (single-frame)
            results = model.predict(source=frame, conf=args.conf, imgsz=640, max_det=120, verbose=False)
            detections = results[0]
            rects = []
            det_info = []  # list of (bbox, class_name, conf)
            if hasattr(detections, 'boxes') and len(detections.boxes) > 0:
                for box in detections.boxes:
                    cls_id = int(box.cls.cpu().numpy())
                    cls_name = model.names.get(cls_id, str(cls_id))
                    conf = float(box.conf.cpu().numpy())
                    if cls_name not in VEHICLE_CLASSES:
                        continue
                    xyxy = box.xyxy.cpu().numpy().astype(int)[0]
                    x1,y1,x2,y2 = int(xyxy[0]),int(xyxy[1]),int(xyxy[2]),int(xyxy[3])
                    rects.append((x1,y1,x2,y2))
                    det_info.append(((x1,y1,x2,y2), cls_name, conf))

            objects = tracker.update(rects)

            # Determine which objects are inside ROI
            inside_ids = set()
            for oid, centroid in list(objects.items()):
                if point_in_poly(tuple(centroid), ROI_POINTS):
                    tracker.frames_in_roi[oid] += 1
                    inside_ids.add(oid)
                else:
                    tracker.frames_in_roi[oid] = 0

            # Combine IoT info for context -> e.g., loop sensor occupied, pedestrian button pressed, radar speed high
            # Example heuristic: if pedestrian button pressed recently and vehicles in ROI => raise alert
            recent_ped_pressed = False
            recent_loop_occupied = False
            recent_radar_speed_high = False
            now = time.time()
            for topic, info in iot_state.data.items():
                try:
                    val = info['value']
                    if isinstance(val, dict):
                        if 'pressed' in val and val['pressed'] is True and now - info['time'] < 6.0:
                            recent_ped_pressed = True
                        if 'occupied' in val and val['occupied'] is True and now - info['time'] < 6.0:
                            recent_loop_occupied = True
                        if 'speed_kmh' in val and val['speed_kmh'] > 50 and now - info['time'] < 6.0:
                            recent_radar_speed_high = True
                except Exception:
                    pass

            # Detect near-miss pairs inside ROI
            inside_list = list(inside_ids)
            for i in range(len(inside_list)):
                for j in range(i+1, len(inside_list)):
                    oid1 = inside_list[i]; oid2 = inside_list[j]
                    c1 = tracker.objects.get(oid1); c2 = tracker.objects.get(oid2)
                    if c1 is None or c2 is None: continue
                    dist = euclid(c1, c2)
                    if dist < DIST_THRESHOLD:
                        # event combine IoT context to raise severity
                        severity = "low"
                        if recent_ped_pressed or recent_radar_speed_high:
                            severity = "high"
                        details = {"pair": [int(oid1), int(oid2)], "dist_px": dist, "severity": severity, "frame": frame_no}
                        entry = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "frame": frame_no, "event_type":"near_miss", "details": details}
                        log_event_csv(entry)
                        log_event_json(entry)
                        # save crops of pair
                        if SAVE_CROP:
                            try:
                                bbox1 = tracker.bboxes.get(oid1)
                                bbox2 = tracker.bboxes.get(oid2)
                                # crop union
                                x1 = min(bbox1[0], bbox2[0]); y1 = min(bbox1[1], bbox2[1])
                                x2 = max(bbox1[2], bbox2[2]); y2 = max(bbox1[3], bbox2[3])
                                crop = frame[max(0,y1):min(frame.shape[0],y2), max(0,x1):min(frame.shape[1],x2)]
                                fn = os.path.join(CROPS_DIR, f"near_miss_f{frame_no}_ids{oid1}_{oid2}.jpg")
                                cv2.imwrite(fn, crop)
                            except Exception as e:
                                print("[WARN] saving crop failed:", e)

            # Detect loitering/stopped vehicles
            for oid in inside_ids:
                if tracker.frames_in_roi.get(oid,0) >= LOITER_FRAMES:
                    details = {"id": int(oid), "frames": tracker.frames_in_roi[oid]}
                    entry = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "frame": frame_no, "event_type":"loitering", "details": details}
                    log_event_csv(entry)
                    log_event_json(entry)
                    if SAVE_CROP:
                        try:
                            bbox = tracker.bboxes.get(oid)
                            x1,y1,x2,y2 = bbox
                            crop = frame[max(0,y1):min(y2,frame.shape[0]), max(0,x1):min(x2,frame.shape[1])]
                            fn = os.path.join(CROPS_DIR, f"loiter_f{frame_no}_id{oid}.jpg")
                            cv2.imwrite(fn, crop)
                        except Exception as e:
                            print("[WARN] saving loiter crop failed:", e)

            # If IoT indicates pedestrian pressed AND vehicles present in ROI -> high alert
            if recent_ped_pressed and len(inside_ids) > 0:
                details = {"ped_button": True, "vehicles_in_roi": list(map(int, inside_ids))}
                entry = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "frame": frame_no, "event_type":"ped_cross_conflict", "details": details}
                log_event_csv(entry)
                log_event_json(entry)

            # Overlay visualization
            overlay = frame.copy()
            pts = np.array(ROI_POINTS, np.int32).reshape((-1,1,2))
            cv2.polylines(overlay, [pts], isClosed=True, color=(0,0,255), thickness=2)
            cv2.putText(overlay, "ROI (monitor only)", (ROI_POINTS[0][0], ROI_POINTS[0][1]-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

            # draw detections + ids
            for oid, centroid in tracker.objects.items():
                bbox = tracker.bboxes.get(oid, None)
                if bbox is None: continue
                x1,y1,x2,y2 = bbox
                color = (0,255,0)
                if oid in inside_ids: color = (0,165,255)
                cv2.rectangle(overlay, (x1,y1), (x2,y2), color, 2)
                cv2.circle(overlay, (centroid[0], centroid[1]), 3, (255,0,0), -1)
                cv2.putText(overlay, f"ID{oid}", (x1, y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                traj = tracker.trajectories.get(oid, [])
                for k in range(1, len(traj)):
                    cv2.line(overlay, tuple(traj[k-1]), tuple(traj[k]), (150,150,150), 1)
                if tracker.frames_in_roi.get(oid,0) >= LOITER_FRAMES:
                    cv2.putText(overlay, "LOITERING", (x1, y2+18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
                    cv2.rectangle(overlay, (x1,y1), (x2,y2), (0,0,255), 3)

            # show IoT statuses on HUD
            hud_y = 30
            cv2.putText(overlay, f"Frame: {frame_no}", (10, hud_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            hud_y += 30
            cv2.putText(overlay, f"IoT:{len(iot_state.data)} topics", (10, hud_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)
            hud_y += 25
            if recent_ped_pressed:
                cv2.putText(overlay, "PED BUTTON PRESSED!", (10, hud_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
                hud_y += 28
            if recent_radar_speed_high:
                cv2.putText(overlay, "RADAR: HIGH SPEED!", (10, hud_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
                hud_y += 28

            alpha = 0.8
            cv2.addWeighted(overlay, alpha, frame, 1-alpha, 0, frame)
            cv2.imshow("Traffic IoT Monitor", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

    except KeyboardInterrupt:
        print("[INFO] Interrupted by user")

    finally:
        stop_event.set()
        cap.release()
        cv2.destroyAllWindows()
        print("[INFO] Done. Logs:", LOG_CSV, LOG_JSON)

if __name__ == "__main__":
    main()
