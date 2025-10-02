from multiprocessing import Process, Queue
import time
from vehicle_detector import run_detection
from traffic_simulator import run_simulation

# The single video source for the combined video
COMBINED_VIDEO_SOURCE = 'combined_traffic.mp4'

# The ROI positions for each lane within the combined video
ROI_POSITIONS = {
    'north': 200, 
    'south': 600,
    'east': 200,
    'west': 600 
}

def main():
    """Main function to run the ATCS."""
    
    detector_queue = Queue()
    simulator_queue = Queue()
    
    detector_process = Process(target=run_detection, args=(COMBINED_VIDEO_SOURCE, ROI_POSITIONS, detector_queue), daemon=True)
    detector_process.start()
    print("Launched single vehicle detection process.")
    
    simulator_process = Process(target=run_simulation, args=(simulator_queue,), daemon=True)
    simulator_process.start()
    print("Launched traffic simulator.")
    
    last_switch_time = time.time()
    lane_order = list(ROI_POSITIONS.keys())
    current_lane_index = 0
    # Store the last received count to avoid resetting to zero
    last_counts = {lane: 0 for lane in ROI_POSITIONS} 
    
    try:
        while True:
            # a) Read latest counts from the single detector queue
            if not detector_queue.empty():
                last_counts = detector_queue.get()
            
            total_traffic = sum(last_counts.values())
            
            # b) Determine the green duration
            current_green_lane = lane_order[current_lane_index]
            if total_traffic < 1 or all(c < 1 for c in last_counts.values()):
                green_duration = 15
            else:
                sorted_lanes = sorted(last_counts.items(), key=lambda item: item[1], reverse=True)
                current_green_lane = sorted_lanes[0][0]
                proportion = last_counts[current_green_lane] / total_traffic
                green_duration = 15 + proportion * 30
            
            # c) Check if it's time to switch lanes (non-blocking)
            if time.time() - last_switch_time > green_duration:
                current_lane_index = (current_lane_index + 1) % len(lane_order)
                current_green_lane = lane_order[current_lane_index]
                last_switch_time = time.time()
            
            # d) Send the current state and print logs
            lights = {lane: 'red' for lane in ROI_POSITIONS}
            lights[current_green_lane] = 'green'
            
            simulator_queue.put({'lights': lights, 'counts': last_counts})
            
            # Re-added the print statement for logging
            print(f"🚦 Traffic: {last_counts}. Setting {current_green_lane} to GREEN for {green_duration:.2f}s")
            
            time.sleep(0.5)

    except KeyboardInterrupt:
        print("Stopping all processes.")
        
    finally:
        detector_process.terminate()
        simulator_process.terminate()

if __name__ == '__main__':
    main()