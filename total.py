import pandas as pd

df = pd.read_csv("traffic_counts.csv")

total_passed = 0
prev_count = 0
stable_count = 0
min_stable_frames = 2   # require consistency for N frames'
frames_consistent = 0

for count in df["Vehicle_Count"]:
    # Smooth sudden negative drops (noise)
    if prev_count - count > 2:  
        count = prev_count  

    # Stable detection rule
    if count != stable_count:
        stable_count = count
        frames_consistent = 1
    else:
        frames_consistent += 1

    # Only update when stable enough
    if frames_consistent >= min_stable_frames:
        if stable_count > prev_count:
            total_passed += (stable_count - prev_count)
        prev_count = stable_count

print("Total vehicles passed:", total_passed)
