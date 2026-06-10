"""
services/detect_service.py — Person detection using YOLOv8.
Returns bounding boxes for every detected person in a frame.
"""

import logging
import os
from typing import List, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_yolo_model = None


def _get_yolo():
    """Lazy-load YOLOv8 nano model."""
    global _yolo_model
    if _yolo_model is None:
        try:
            from ultralytics import YOLO
            package_root = os.path.dirname(os.path.dirname(__file__))
            local_model = os.path.join(package_root, "yolov8n.pt")
            model_source = local_model if os.path.exists(local_model) else "yolov8n.pt"
            _yolo_model = YOLO(model_source)
            logger.info("YOLOv8n model loaded.")
        except Exception as exc:
            logger.error("YOLO init error: %s", exc)
    return _yolo_model


def detect_persons(frame_bgr: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
    """
    Detect all persons in a BGR frame.
    Returns a list of (x1, y1, x2, y2, confidence) tuples.
    Only class 0 (person) detections are returned.
    Optimized for CPU speed.
    """
    try:
        model = _get_yolo()
        if model is None:
            return []

        # Run inference with lower confidence threshold for speed
        # half=True uses FP16 for slight speedup if available
        results = model(
            frame_bgr, 
            classes=[0], 
            conf=0.25,  # Lower threshold = faster (default 0.25)
            iou=0.45,  # Lower IOU threshold = faster
            verbose=False
        )
        detections = []

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                conf = float(box.conf[0])
                detections.append((x1, y1, x2, y2, conf))

        return detections
    except Exception as exc:
        logger.error("detect_persons error: %s", exc)
        return []


def draw_boxes(frame_bgr: np.ndarray, detections: list, tracks: list = None) -> np.ndarray:
    """
    Draw bounding boxes on a copy of the frame.
    If tracks are provided (from DeepSORT), show track IDs.
    Returns the annotated frame.
    """
    import cv2
    frame_out = frame_bgr.copy()

    for (x1, y1, x2, y2, conf) in detections:
        cv2.rectangle(frame_out, (x1, y1), (x2, y2), (0, 180, 255), 2)
        cv2.putText(frame_out, f"{conf:.2f}", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 180, 255), 1)

    if tracks:
        for track in tracks:
            if not track.is_confirmed():
                continue
            tid = track.track_id
            ltrb = track.to_ltrb()
            tx1, ty1, tx2, ty2 = int(ltrb[0]), int(ltrb[1]), int(ltrb[2]), int(ltrb[3])
            cv2.rectangle(frame_out, (tx1, ty1), (tx2, ty2), (0, 255, 100), 2)
            cv2.putText(frame_out, f"ID:{tid}", (tx1, ty1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 100), 2)

    return frame_out
