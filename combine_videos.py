import cv2
import numpy as np

def combine_videos(video_paths, output_path, frame_size=(640, 480)):
    """
    Combines four video streams into a single video file in a 2x2 grid.
    """
    caps = [cv2.VideoCapture(path) for path in video_paths]
    
    # Get video properties for the VideoWriter
    fps = caps[0].get(cv2.CAP_PROP_FPS)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_size[0]*2, frame_size[1]*2))

    while all(cap.isOpened() for cap in caps):
        frames = [cap.read()[1] for cap in caps]
        if not all(frame is not None for frame in frames):
            # Loop videos if they are short
            for i, cap in enumerate(caps):
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        # Resize all frames to the same size
        resized_frames = [cv2.resize(frame, frame_size) for frame in frames]

        # Combine frames into a 2x2 grid
        top_row = cv2.hconcat([resized_frames[0], resized_frames[1]])
        bottom_row = cv2.hconcat([resized_frames[2], resized_frames[3]])
        combined_frame = cv2.vconcat([top_row, bottom_row])

        # Write the combined frame to the output video
        out.write(combined_frame)
        
        cv2.imshow("Combined Video", combined_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release resources
    for cap in caps:
        cap.release()
    out.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # Specify your four video files here
    video_sources = [
        'north.mp4',
        'south.mp4',
        'east.mp4',
        'west.mp4'
    ]
    combine_videos(video_sources, 'combined_traffic.mp4')