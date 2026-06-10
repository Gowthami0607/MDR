import os
import cv2
from services.detect_service import detect_persons

# Try both relative and absolute paths
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
video_path_rel = os.path.join("mdr_backend", "static", "uploads", "20260502072217672801_WhatsApp_Video_2026-05-02_at_12.41.22_PM.mp4")
video_path_abs = os.path.join(base_dir, "mdr_backend", "static", "uploads", "20260502072217672801_WhatsApp_Video_2026-05-02_at_12.41.22_PM.mp4")

print("Base dir:", base_dir)
print("Relative video path:", video_path_rel)
print("Absolute video path:", video_path_abs)
print("Relative exists:", os.path.exists(video_path_rel))
print("Absolute exists:", os.path.exists(video_path_abs))

# Use absolute path
video_path = video_path_abs

cap = cv2.VideoCapture(video_path)
print("cv2 cap.isOpened():", cap.isOpened())
if cap.isOpened():
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    print("cv2 total_frames:", total_frames)
    print("cv2 fps:", fps)
    print("cv2 width:", width)
    print("cv2 height:", height)
    ret, frame = cap.read()
    print("cv2 ret:", ret)
    if ret:
        print("cv2 Frame shape:", frame.shape)
        detections = detect_persons(frame)
        print("Total detections:", len(detections))
        for d in detections:
            print(" ->", d)
    cap.release()
else:
    print("cv2 failed, trying moviepy")
    try:
        from moviepy.editor import VideoFileClip
        clip = VideoFileClip(video_path)
        print("moviepy fps:", clip.fps)
        print("moviepy duration:", clip.duration)
        total_frames = int(clip.fps * clip.duration)
        print("moviepy total_frames:", total_frames)
        if total_frames > 0:
            frame = clip.get_frame(0)
            print("moviepy Frame shape:", frame.shape)
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            detections = detect_persons(frame_bgr)
            print("Total detections:", len(detections))
            for d in detections:
                print(" ->", d)
        clip.close()
    except Exception as e:
        print("moviepy error:", e)