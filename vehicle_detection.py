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
roi_offset = 40

# Keep track of vehicles counted
counted_ids = set()
total_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_id += 1
    timestamp = round(time.time() - start_time, 2)

    # Use tracker
    results = model.track(source=frame, tracker="bytetrack.yaml", persist=True, verbose=False)

    count_in_frame = 0
    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            label = model.names[cls]

            if label not in ["car", "bus", "truck", "motorbike"]:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)

            # Draw box and label
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{label}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # Count vehicle when it crosses ROI
            if box.id is not None:
                track_id = int(box.id[0])
                if (roi_y - roi_offset) <= cy <= (roi_y + roi_offset) and track_id not in counted_ids:
                    total_count += 1
                    counted_ids.add(track_id)

            # Optional: count vehicles in ROI (visual)
            if (roi_y - roi_offset) <= cy <= (roi_y + roi_offset):
                count_in_frame += 1

    # Write CSV
    writer.writerow([timestamp, frame_id, total_count])

    # Display ROI and count
    cv2.line(frame, (0, roi_y), (frame.shape[1], roi_y), (255, 0, 0), 2)
    cv2.putText(frame, f"Vehicles counted: {total_count}", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.imshow("YOLO Traffic Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
csv_file.close()
cv2.destroyAllWindows()
print(f"[INFO] Vehicle counts saved to {output_file}")
