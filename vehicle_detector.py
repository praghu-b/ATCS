import cv2
from ultralytics import YOLO
import time
from collections import deque
from multiprocessing import Queue
import sys

def run_detection(video_path, roi_positions, queue):
    """
    Detects vehicles in a combined video and sends live counts for each lane.
    Displays the analysis video feed in a separate window.
    """
    try:
        model = YOLO("yolov8n.pt") 
        cap = cv2.VideoCapture(video_path)
    except Exception as e:
        print(f"Error loading model or video: {e}", file=sys.stderr)
        return

    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}", file=sys.stderr)
        return

    counted_ids = {lane: set() for lane in roi_positions}
    total_counts = {lane: 0 for lane in roi_positions}
    
    roi_offset = 40
    frame_skip = 3 
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        
        frame_count += 1
        if frame_count % frame_skip != 0:
            continue

        results = model.track(source=frame, tracker="bytetrack.yaml", persist=True, verbose=False)
        
        annotated_frame = frame.copy()

        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                label = model.names[cls]
                if label not in ["car", "bus", "truck", "motorbike"]:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                
                # Draw box and label on the frame
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(annotated_frame, f"{label}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                if box.id is not None:
                    track_id = int(box.id[0])
                    
                    for lane, roi_y in roi_positions.items():
                        if (roi_y - roi_offset) <= cy <= (roi_y + roi_offset) and track_id not in counted_ids[lane]:
                            total_counts[lane] += 1
                            counted_ids[lane].add(track_id)
                            break 

        # Draw ROI lines on the frame
        for lane, roi_y in roi_positions.items():
            cv2.line(annotated_frame, (0, roi_y), (annotated_frame.shape[1], roi_y), (255, 0, 0), 2)
        
        # Display the frame and handle exit
        cv2.imshow("Video Analysis", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        queue.put(total_counts)
        time.sleep(0.01)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    from multiprocessing import Queue
    
    ROIS = {
        'north': 200, 
        'south': 600,
        'east': 200,
        'west': 600 
    }
    
    q = Queue()
    run_detection('combined_traffic.mp4', ROIS, q)