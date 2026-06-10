"""
services/at_risk_capture_service.py
────────────────────────────────────
When an unknown / non-MDR person is identified as at-risk (Medium / High / Critical),
this service:
  1. Crops their bounding-box from the live frame
  2. Saves the crop as a JPEG under  mdr_backend/data/at_risk_captures/<date>/
  3. Appends a row to  mdr_backend/data/at_risk_captures/at_risk_log.csv

CSV columns
-----------
timestamp, session_id, track_id, risk_level, risk_score,
distance_meters, duration_seconds, mdr_patient_name,
ward, camera_id, image_path
"""

import csv
import logging
import os
from datetime import datetime
from typing import Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ── Output paths ─────────────────────────────────────────────────────────────
# __file__ = mdr_backend/services/at_risk_capture_service.py
# ..       = mdr_backend/
# data/at_risk_captures = mdr_backend/data/at_risk_captures/
_BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "data", "at_risk_captures")
)
_CSV_PATH = os.path.join(_BASE_DIR, "at_risk_log.csv")

_CSV_HEADERS = [
    "timestamp",
    "session_id",
    "track_id",
    "risk_level",
    "risk_score",
    "distance_meters",
    "duration_seconds",
    "mdr_patient_name",
    "ward",
    "camera_id",
    "image_path",
]

# Minimum risk score to trigger a capture (matches Medium threshold)
_MIN_RISK_SCORE = 0.30

# Padding added around the bounding box when cropping (pixels)
_CROP_PADDING = 20


def _ensure_dirs(date_str: str) -> str:
    """Create output directories if they don't exist. Returns the day folder path."""
    day_dir = os.path.join(_BASE_DIR, date_str)
    os.makedirs(day_dir, exist_ok=True)
    return day_dir


def _ensure_csv():
    """Create the CSV with headers if it doesn't exist yet."""
    os.makedirs(_BASE_DIR, exist_ok=True)
    if not os.path.exists(_CSV_PATH):
        with open(_CSV_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=_CSV_HEADERS)
            writer.writeheader()
        logger.info("Created at_risk_log.csv at %s", _CSV_PATH)


def _crop_person(frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
    """
    Crop the person ROI from the frame with padding.
    Returns None if the crop is too small to be useful.
    """
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox

    # Apply padding, clamped to frame bounds
    x1 = max(0, x1 - _CROP_PADDING)
    y1 = max(0, y1 - _CROP_PADDING)
    x2 = min(w, x2 + _CROP_PADDING)
    y2 = min(h, y2 + _CROP_PADDING)

    if (x2 - x1) < 30 or (y2 - y1) < 50:
        logger.debug("Crop too small (%dx%d), skipping", x2 - x1, y2 - y1)
        return None

    return frame[y1:y2, x1:x2].copy()


def _draw_overlay(crop: np.ndarray, track_id: str, risk_level: str, risk_score: float) -> np.ndarray:
    """Draw a risk label overlay on the crop for easy visual identification."""
    overlay = crop.copy()

    # Colour by risk level (BGR)
    color_map = {
        "Critical": (0,   0,   220),
        "High":     (0,   100, 255),
        "Medium":   (0,   200, 255),
    }
    color = color_map.get(risk_level, (180, 180, 180))

    # Semi-transparent banner at the bottom
    banner_h = max(24, int(crop.shape[0] * 0.12))
    banner   = overlay[crop.shape[0] - banner_h:, :]
    banner[:] = (banner * 0.4 + np.array(color) * 0.6).astype(np.uint8)

    label = f"{track_id}  {risk_level}  {risk_score:.0%}"
    cv2.putText(
        overlay, label,
        (4, crop.shape[0] - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45, (255, 255, 255), 1, cv2.LINE_AA,
    )

    # Coloured border
    cv2.rectangle(overlay, (0, 0), (crop.shape[1] - 1, crop.shape[0] - 1), color, 2)
    return overlay


def capture_at_risk_person(
    frame: np.ndarray,
    bbox: Tuple[int, int, int, int],
    track_id: str,
    risk_level: str,
    risk_score: float,
    distance_meters: float,
    duration_seconds: float,
    mdr_patient_name: str,
    session_id: str = "unknown",
    ward: str = "general_ward",
    camera_id: str = "webcam",
) -> Optional[str]:
    """
    Capture and save an at-risk unknown person.

    Returns the absolute image path (str) if saved successfully, else None.
    """
    if risk_score < _MIN_RISK_SCORE:
        return None

    try:
        now      = datetime.utcnow()
        date_str = now.strftime("%Y-%m-%d")
        ts_str   = now.strftime("%Y%m%d_%H%M%S")

        _ensure_csv()
        day_dir = _ensure_dirs(date_str)

        # ── 1. Crop ────────────────────────────────────────────────────────
        crop = _crop_person(frame, bbox)
        if crop is None:
            logger.warning("Could not crop person %s — bbox too small", track_id)
            return None

        # ── 2. Overlay ─────────────────────────────────────────────────────
        crop = _draw_overlay(crop, track_id, risk_level, risk_score)

        # ── 3. Save image ──────────────────────────────────────────────────
        safe_tid  = track_id.replace("/", "_")
        safe_ward = ward.replace(" ", "_")
        filename  = f"{ts_str}_{safe_tid}_{risk_level}_{safe_ward}.jpg"
        abs_path  = os.path.join(day_dir, filename)

        success = cv2.imwrite(abs_path, crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not success:
            logger.error("cv2.imwrite failed for %s", abs_path)
            return None

        logger.info(
            "At-risk capture saved: %s | %s | dist=%.2fm | risk=%.0f%%",
            abs_path, risk_level, distance_meters, risk_score * 100,
        )

        # ── 4. Append to CSV ───────────────────────────────────────────────
        row = {
            "timestamp":        now.isoformat(),
            "session_id":       session_id,
            "track_id":         track_id,
            "risk_level":       risk_level,
            "risk_score":       round(risk_score, 4),
            "distance_meters":  round(distance_meters, 2),
            "duration_seconds": round(duration_seconds, 1),
            "mdr_patient_name": mdr_patient_name,
            "ward":             ward,
            "camera_id":        camera_id,
            "image_path":       abs_path,   # absolute path so it always works
        }
        with open(_CSV_PATH, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=_CSV_HEADERS)
            writer.writerow(row)

        return abs_path

    except Exception as exc:
        logger.error("capture_at_risk_person error: %s", exc)
        return None


def get_at_risk_log(limit: int = 100) -> list:
    """
    Read the CSV and return recent entries as a list of dicts.
    Most recent first.
    """
    try:
        _ensure_csv()
        rows = []
        with open(_CSV_PATH, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(row)
        rows.reverse()   # most recent first
        return rows[:limit]
    except Exception as exc:
        logger.error("get_at_risk_log error: %s", exc)
        return []


def get_csv_path() -> str:
    """Return the absolute path to the CSV log file."""
    return os.path.abspath(_CSV_PATH)