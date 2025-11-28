import cv2
import numpy as np
from ultralytics import YOLO
import time
import winsound  # chỉ dùng cho Windows

# --- 1. Tải mô hình YOLOv8 ---
model = YOLO("yolov8n.pt")

# --- 2. Mở video ---
# ⚠️ Đặt đúng tên file video trong cùng thư mục
video_path = "traffic_facebook.mp4.mp4"  # hoặc "traffic_facebook.mp4"
cap = cv2.VideoCapture(video_path)

# --- 3. Kiểm tra mở video ---
if not cap.isOpened():
    print("❌ Không mở được video/camera! Kiểm tra lại đường dẫn hoặc quyền truy cập.")
    exit()

# --- 4. Cấu hình vùng cảnh báo ---
# Vị trí: đặt ở ngay đoạn ngã tư đông người (theo hình bạn gửi)
# Điều chỉnh x, y, w, h nếu muốn tinh chỉnh vị trí
alert_zone = (280, 60, 220, 170)  # (x, y, width, height)

# --- 5. Hàm kiểm tra vật thể nằm trong vùng ---
def in_alert_zone(x, y, w, h, zone):
    zx, zy, zw, zh = zone
    return zx < x + w/2 < zx + zw and zy < y + h/2 < zy + zh

# --- 6. Vòng lặp phát hiện ---
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("✅ Đã đọc hết video hoặc có lỗi khi đọc khung hình.")
        break

    results = model(frame, verbose=False)[0]
    x, y, w, h = alert_zone

    # --- Vẽ vùng cảnh báo ---
    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 3)
    cv2.putText(frame, "Danger Zone", (x + 40, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.circle(frame, (x + w // 2, y + h // 2), 60, (0, 0, 255), 2)

    alert_triggered = False

    # --- Duyệt qua các đối tượng phát hiện ---
    for box in results.boxes:
        cls = int(box.cls[0])
        label = model.names[cls]
        conf = float(box.conf[0])
        bx, by, bw, bh = map(int, box.xywh[0])

        # Chỉ quan tâm các đối tượng nguy cơ
        if label in ["person", "motorbike", "car", "bus", "truck"]:
            color = (0, 255, 0)
            if in_alert_zone(bx, by, bw, bh, alert_zone):
                alert_triggered = True
                color = (0, 0, 255)

            cv2.rectangle(frame, (bx - bw // 2, by - bh // 2), (bx + bw // 2, by + bh // 2), color, 2)
            cv2.putText(frame, label, (bx - 20, by - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # --- 7. Hiển thị cảnh báo ---
    if alert_triggered:
        cv2.putText(frame, "⚠ RUI RO !", (130, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 4)
        winsound.Beep(1000, 300)  # Âm cảnh báo: tần số 1000Hz, 300ms

    cv2.imshow("Traffic Risk Detection", frame)

    # --- 8. Nhấn 'q' để thoát ---
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- 9. Giải phóng tài nguyên ---
cap.release()
cv2.destroyAllWindows()
