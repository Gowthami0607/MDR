"""
services/tracking_service.py — Multi-person tracking with DeepSORT.
Assigns persistent track IDs to detected bounding boxes across frames.
"""

import logging
from typing import List, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_tracker = None


def _get_tracker():
    """Lazy-load DeepSORT tracker."""
    global _tracker
    if _tracker is None:
        try:
            from deep_sort_realtime.deepsort_tracker import DeepSort
            _tracker = DeepSort(
                max_age=30,            # frames to keep a lost track alive
                n_init=3,              # consecutive detections to confirm track
                nms_max_overlap=0.7,
                max_cosine_distance=0.3,
                nn_budget=None,
                embedder="mobilenet",  # fast appearance model
                half=False,
                bgr=True,
            )
            logger.info("DeepSORT tracker initialised.")
        except Exception as exc:
            logger.error("DeepSORT init error: %s", exc)
    return _tracker


def init_tracker():
    """Return a tracker instance for callers that keep it in their pipeline."""
    return _get_tracker()


def update_tracker(tracker,
                   detections: List[Tuple],
                   frame_bgr: np.ndarray) -> list:
    """Update the supplied tracker with YOLO detections."""
    try:
        if tracker is None:
            return []

        raw = []
        for (x1, y1, x2, y2, conf) in detections:
            w = max(0, x2 - x1)
            h = max(0, y2 - y1)
            if w == 0 or h == 0:
                continue
            raw.append(([x1, y1, w, h], conf, 0))

        tracks = tracker.update_tracks(raw, frame=frame_bgr)
        return [t for t in tracks if t.is_confirmed()]
    except Exception as exc:
        logger.error("update_tracker error: %s", exc)
        return []


def update_tracks(frame_bgr: np.ndarray,
                  detections: List[Tuple]) -> list:
    """
    Update the tracker with new detections and return confirmed tracks.

    Parameters
    ----------
    frame_bgr  : current video frame
    detections : list of (x1, y1, x2, y2, confidence) from detect_service

    Returns
    -------
    List of confirmed DeepSORT Track objects.
    Each track has .track_id and .to_ltrb() (left, top, right, bottom).
    """
    try:
        return update_tracker(_get_tracker(), detections, frame_bgr)
    except Exception as exc:
        logger.error("update_tracks error: %s", exc)
        return []


def get_centroid(track) -> Tuple[float, float]:
    """Return the (cx, cy) pixel centroid of a track bounding box."""
    try:
        ltrb = track.to_ltrb()
        cx = (ltrb[0] + ltrb[2]) / 2.0
        cy = (ltrb[1] + ltrb[3]) / 2.0
        return float(cx), float(cy)
    except Exception as exc:
        logger.error("get_centroid error: %s", exc)
        return 0.0, 0.0


def pixel_to_metres(pixel_distance: float,
                    frame_width: int = 1280,
                    real_width_metres: float = 6.0) -> float:
    """
    Convert a pixel distance to approximate metres.
    Assumes a fixed real-world width for the camera field of view.
    Adjust real_width_metres to match your camera setup.
    """
    try:
        scale = real_width_metres / frame_width
        return pixel_distance * scale
    except Exception:
        return 0.0
