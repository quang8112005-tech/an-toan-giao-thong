"""
traffic_monitor.py

Yêu cầu:
- Python 3.8+
- pip install ultralytics opencv-python numpy pandas

Chạy:
python traffic_monitor.py --video path/to/video.mp4
hoặc
python traffic_monitor.py --camera 0

Ghi chú:
- Điều chỉnh ROI_POINTS, DIST_THRESHOLD, LOITER_FRAMES ở phần cấu hình.
- File log: events_log.csv
"""

import argparse
import time
import math
from collections import deque, OrderedDict
import csv
import os

import numpy as np
import cv2
import pandas as pd

# ultralytics YOLO v8
# pip install ultralytics
from ultralytics import YOLO

# -----------------------------
# CẤU HÌNH (chỉnh ở đây)
# -----------------------------
MODEL_PATH = "yolov8n.pt"  # hoặc yolov8s.pt tùy bạn
CONF_THRESHOLD = 0.35
ROI_POINTS = [(400,300),(900,300),(1200,700),(200,700)]  # ví dụ: đa giác (x,y). Chỉnh theo khung hình video bạn
VEHICLE_CLASSES = ["car","motorcycle","bus","truck","bicycle"]  # class names of COCO
DIST_THRESHOLD = 80         # pixel distance -> near-miss alarm (tune to camera)
LOITER_FRAMES = 60          # số frame liên tiếp trong ROI => báo "dừng/ứng"
MAX_DISAPPEARED = 30        # nếu không thấy trong bao nhiêu frame => xoá tracker
LOG_CSV = "events_log.csv"
USE_CAMERA_CENTER_AS_REF = False  # nếu True dùng tọa độ frame center để ước tính hướng
# -----------------------------

# Basic centroid tracker (kept simple and transparent)
class CentroidTracker:
    def __init__(self, max_disappeared=MAX_DISAPPEARED):
        self.nextObjectID = 0
        self.objects = OrderedDict()  # objectID -> centroid
        self.bboxes = OrderedDict()   # objectID -> bbox
        self.disappeared = OrderedDict()
        self.frames_in_roi = OrderedDict()  # count frames inside ROI
        self.trajectories = OrderedDict()   # objectID -> deque of centroids
        self.max_disappeared = max_disappeared

    def register(self, centroid, bbox):
        self.objects[self.nextObjectID] = centroid
        self.bboxes[self.nextObjectID] = bbox
        self.disappeared[self.nextObjectID] = 0
        self.frames_in_roi[self.nextObjectID] = 0
        self.trajectories[self.nextObjectID] = deque(maxlen=30)
        self.trajectories[self.nextObjectID].append(centroid)
        self.nextObjectID += 1

    def deregister(self, objectID):
        del self.objects[objectID]
        del self.bboxes[objectID]
        del self.disappeared[objectID]
        del self.frames_in_roi[objectID]
        del self.trajectories[objectID]

    def update(self, rects):
        """
        rects: list of bbox tuples (startX, startY, endX, endY)
        returns dict objectID->centroid
        """
        if len(rects) == 0:
            # mark disappeared
            to_deregister = []
            for oid in list(self.disappeared.keys()):
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_disappeared:
                    to_deregister.append(oid)
            for oid in to_deregister:
                self.deregister(oid)
            return self.objects

        inputCentroids = []
        for (startX, startY, endX, endY) in rects:
            cX = int((startX + endX) / 2.0)
            cY = int((startY + endY) / 2.0)
            inputCentroids.append((cX, cY))

        if len(self.objects) == 0:
            for i in range(len(inputCentroids)):
                self.register(inputCentroids[i], rects[i])
        else:
            objectIDs = list(self.objects.keys())
            objectCentroids = list(self.objects.values())

            # distance matrix
            D = np.linalg.norm(np.array(objectCentroids)[:, None] - np.array(inputCentroids)[None, :], axis=2)
            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            usedRows, usedCols = set(), set()
            for (row, col) in zip(rows, cols):
                if row in usedRows or col in usedCols:
                    continue
                if D[row, col] > 200:  # if too far, skip (may be new object)
                    continue
                objectID = objectIDs[row]
                self.objects[objectID] = inputCentroids[col]
                self.bboxes[objectID] = rects[col]
                self.disappeared[objectID] = 0
                self.trajectories[objectID].append(inputCentroids[col])
                usedRows.add(row)
                usedCols.add(col)

            # any unused objectIDs -> increment disappeared
            unusedRows = set(range(0, D.shape[0])).difference(usedRows)
            for row in unusedRows:
                objectID = objectIDs[row]
                self.disappeared[objectID] += 1
                if self.disappeared[objectID] > self.max_disappeared:
                    self.deregister(objectID)

            # any unused inputCentroids -> register
            unusedCols = set(range(0, D.shape[1])).difference(usedCols)
            for col in unusedCols:
                self.register(inputCentroids[col], rects[col])

        return self.objects

# utility
def point_in_poly(pt, poly):
    # poly: list of (x,y)
    return cv2.pointPolygonTest(np.array(poly, dtype=np.int32), pt, False) >= 0

def euclid(a,b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

def write_event_log(event_type, frame_no, info):
    file_exists = os.path.isfile(LOG_CSV)
    with open(LOG_CSV, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(['timestamp','frame','event_type','info'])
        writer.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), frame_no, event_type, info])

# map YOLO class id -> name (COCO)
COCO_NAMES = [
"person","bicycle","car","motorcycle","airplane","bus","train","truck","boat","traffic light",
"fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow",
"elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee",
"skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket",
"bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple","sandwich","orange","broccoli","carrot",
"hot dog","pizza","donut","cake","chair","couch","potted plant","bed","dining table","toilet","tv","laptop","mouse",
"remote","keyboard","cell phone","microwave","oven","toaster","sink","refrigerator","book","clock","vase","scissors",
"teddy bear","hair drier","toothbrush"
]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', help='path to video file', default=None)
    parser.add_argument('--camera', type=int, help='camera index', default=None)
    args = parser.parse_args()

    # load model
    model = YOLO(MODEL_PATH)

    # open video/camera
    if args.video:
        cap = cv2.VideoCapture(args.video)
    else:
        cam_index = 0 if args.camera is None else args.camera
        cap = cv2.VideoCapture(cam_index)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    # init tracker
    tracker = CentroidTracker()

    frame_no = 0
    print("Starting processing... Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_no += 1
        # run YOLO inference (batch size 1)
        results = model.predict(source=frame, conf=CONF_THRESHOLD, imgsz=640, max_det=100, verbose=False)
        # model.predict returns list-like; pick first
        detections = results[0]

        rects = []
        det_info = []  # store (bbox, class_name, conf)
        if hasattr(detections, 'boxes') and len(detections.boxes) > 0:
            for box in detections.boxes:
                cls_id = int(box.cls.cpu().numpy())
                cls_name = COCO_NAMES[cls_id] if cls_id < len(COCO_NAMES) else str(cls_id)
                conf = float(box.conf.cpu().numpy())
                if cls_name not in VEHICLE_CLASSES:
                    continue
                xyxy = box.xyxy.cpu().numpy().astype(int)[0]  # [x1,y1,x2,y2]
                x1,y1,x2,y2 = int(xyxy[0]),int(xyxy[1]),int(xyxy[2]),int(xyxy[3])
                rects.append((x1,y1,x2,y2))
                det_info.append(((x1,y1,x2,y2), cls_name, conf))

        objects = tracker.update(rects)

        # Analyse: which objects are inside ROI
        inside_ids = set()
        for oid, centroid in objects.items():
            if point_in_poly(tuple(centroid), ROI_POINTS):
                tracker.frames_in_roi[oid] += 1
                inside_ids.add(oid)
            else:
                tracker.frames_in_roi[oid] = 0

        # Check near-miss: any pair of inside_ids closer than DIST_THRESHOLD
        inside_list = list(inside_ids)
        for i in range(len(inside_list)):
            for j in range(i+1, len(inside_list)):
                oid1 = inside_list[i]; oid2 = inside_list[j]
                c1 = tracker.objects.get(oid1); c2 = tracker.objects.get(oid2)
                if c1 is None or c2 is None:
                    continue
                dist = euclid(c1, c2)
                if dist < DIST_THRESHOLD:
                    # draw alert and log
                    info = f"near_miss between ID{oid1} and ID{oid2}, dist={dist:.1f}"
                    write_event_log("near_miss", frame_no, info)
                    # annotate on frame later

        # Check loitering / stopped in ROI
        for oid in inside_ids:
            if tracker.frames_in_roi.get(oid,0) >= LOITER_FRAMES:
                info = f"loitering ID{oid}, frames={tracker.frames_in_roi[oid]}"
                write_event_log("loitering", frame_no, info)

        # draw overlays
        overlay = frame.copy()
        # draw ROI polygon
        pts = np.array(ROI_POINTS, np.int32).reshape((-1,1,2))
        cv2.polylines(overlay, [pts], isClosed=True, color=(0,0,255), thickness=2)
        cv2.putText(overlay, "ROI (monitor only)", (ROI_POINTS[0][0], ROI_POINTS[0][1]-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

        # draw detections + IDs
        for oid, centroid in tracker.objects.items():
            bbox = tracker.bboxes.get(oid, None)
            if bbox is not None:
                x1,y1,x2,y2 = bbox
                # find class/conf for bbox (best-effort by IoU)
                cls_text = ""
                best_iou = 0
                for (b,cls,conf) in det_info:
                    iou = 0
                    # compute IoU
                    bx1,by1,bx2,by2 = b
                    ix1 = max(x1,bx1); iy1 = max(y1,by1); ix2 = min(x2,bx2); iy2 = min(y2,by2)
                    if ix2>ix1 and iy2>iy1:
                        inter = (ix2-ix1)*(iy2-iy1)
                        union = (x2-x1)*(y2-y1) + (bx2-bx1)*(by2-by1) - inter
                        iou = inter/union if union>0 else 0
                    if iou > best_iou:
                        best_iou = iou
                        cls_text = cls
                color = (0,255,0)
                if oid in inside_ids:
                    color = (0,165,255)  # orange for inside ROI
                cv2.rectangle(overlay, (x1,y1), (x2,y2), color, 2)
                cv2.circle(overlay, (centroid[0], centroid[1]), 3, (255,0,0), -1)
                text = f"ID{oid} {cls_text}"
                cv2.putText(overlay, text, (x1, y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

                # draw trajectory
                traj = tracker.trajectories.get(oid, [])
                for k in range(1, len(traj)):
                    cv2.line(overlay, tuple(traj[k-1]), tuple(traj[k]), (150,150,150), 1)

                # highlight loitering
                if tracker.frames_in_roi.get(oid,0) >= LOITER_FRAMES:
                    cv2.putText(overlay, "LOITERING", (x1, y2+18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
                    cv2.rectangle(overlay, (x1,y1), (x2,y2), (0,0,255), 3)

        # draw near-miss pairs explicitly (to make visible)
        inside_list = list(inside_ids)
        for i in range(len(inside_list)):
            for j in range(i+1, len(inside_list)):
                oid1 = inside_list[i]; oid2 = inside_list[j]
                c1 = tracker.objects.get(oid1); c2 = tracker.objects.get(oid2)
                if c1 is None or c2 is None: continue
                dist = euclid(c1,c2)
                if dist < DIST_THRESHOLD:
                    # red line + text
                    cv2.line(overlay, tuple(c1), tuple(c2), (0,0,255), 2)
                    mid = (int((c1[0]+c2[0])/2), int((c1[1]+c2[1])/2))
                    cv2.putText(overlay, f"NEAR-MISS {int(dist)}", mid, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)

        alpha = 0.8
        cv2.addWeighted(overlay, alpha, frame, 1-alpha, 0, frame)

        # HUD
        cv2.putText(frame, f"Frame: {frame_no}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)
        cv2.putText(frame, f"Objects: {len(tracker.objects)}", (10,60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 1)
        cv2.imshow("Traffic Monitor", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Done. Events logged to", LOG_CSV)

if __name__ == "__main__":
    main()
