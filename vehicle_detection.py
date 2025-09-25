from ultralytics import YOLO
import cv2
import csv
import time

# Load YOLOv8 model
model = YOLO("yolov8s.pt")

# Open video
cap = cv2.VideoCapture("traffic_crop.mp4")

# CSV output
output_file = "traffic_counts.csv"
csv_file = open(output_file, mode="w", newline="")
writer = csv.writer(csv_file)
writer.writerow(["Timestamp", "Frame", "Vehicle_Count"])  # header

frame_id = 0
start_time = time.time()

# ROI line position
roi_y = 200
roi_offset = 40   # band height

prev_count = 0
stable_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_id += 1
    timestamp = round(time.time() - start_time, 2)

    results = model(frame, verbose=False)

    # Count vehicles only inside ROI
    count = 0
    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            label = model.names[cls]
            if label in ["car", "bus", "truck", "motorbike"]:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                if (roi_y - roi_offset) <= cy <= (roi_y + roi_offset):
                    count += 1
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, label, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)


    # Noise filter: if count drops sharply, ignore for 1 frame
    if abs(count - prev_count) > 3:  
        count = prev_count  
    else:
        prev_count = count

    stable_count = count

    writer.writerow([timestamp, frame_id, stable_count])

    # Display
    cv2.line(frame, (0, roi_y), (frame.shape[1], roi_y), (255, 0, 0), 2)
    cv2.putText(frame, f"Vehicles in ROI: {stable_count}", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.imshow("YOLO Traffic Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
csv_file.close()
cv2.destroyAllWindows()
print(f"[INFO] Vehicle counts saved to {output_file}")
