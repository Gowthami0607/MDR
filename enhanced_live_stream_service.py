"""
services/enhanced_live_stream_service.py — Optimized real-time MDR detection.
Integrates cached face recognition, enhanced contact detection, and intelligent alerting.
Designed for scalable real-time processing with minimal latency.
"""

import logging
import time
from typing import Dict, List, Tuple, Optional
from datetime import datetime

import cv2
import numpy as np

from app import socketio, mongo
from models.patient_model import Patient
from services.detect_service import detect_persons
from services.face_service import extract_face_from_frame
from services.face_recognition_cache import (
    match_embedding_to_patient,
    refresh_embedding_cache,
    get_performance_stats,
)
from services.enhanced_contact_service import (
    init_session,
    detect_contact,
    check_contact_thresholds,
    save_contact_to_db,
    mark_contact_alerted,
    cleanup_session,
)
from services.alert_coordinator import (
    generate_contact_alert,
    generate_mdr_detection_alert,
)

logger = logging.getLogger(__name__)

# Session tracking: {session_id: {...}}
_active_sessions: Dict[str, dict] = {}

# Performance metrics
_performance_stats = {
    "total_frames": 0,
    "avg_frame_time_ms": 0.0,
    "detections": 0,
    "mdr_matches": 0,
    "contacts_detected": 0,
    "alerts_generated": 0,
}


# ────────────────────────────────────────────────────────────────────
# SESSION MANAGEMENT
# ────────────────────────────────────────────────────────────────────

def init_live_session(
    session_id: str,
    ward: str = "general_ward",
    camera_id: str = "webcam",
) -> dict:
    """Initialize a live stream session for real-time processing."""
    try:
        if session_id in _active_sessions:
            logger.debug("Session reinitialized: %s", session_id)
            cleanup_session(session_id)

        session_data = {
            "session_id": session_id,
            "ward": ward,
            "camera_id": camera_id,
            "started_at": datetime.utcnow(),
            "frame_count": 0,
            "mdr_detections": [],
            "contacts": {},
            "alerts": [],
            "performance": {
                "min_frame_time_ms": float('inf'),
                "max_frame_time_ms": 0.0,
                "total_time_ms": 0.0,
            }
        }

        _active_sessions[session_id] = session_data
        init_session(session_id)  # Initialize contact tracking

        # Refresh embedding cache on session start
        refresh_embedding_cache(force=True)

        logger.info("✓ Live session initialized: %s | ward=%s | camera=%s", session_id, ward, camera_id)
        return session_data

    except Exception as exc:
        logger.error("init_live_session error: %s", exc)
        return {}


def cleanup_live_session(session_id: str) -> Dict:
    """Cleanup a live stream session and return final statistics."""
    try:
        if session_id not in _active_sessions:
            return {}

        session_data = _active_sessions.pop(session_id)
        contact_count = cleanup_session(session_id)

        duration_seconds = (datetime.utcnow() - session_data["started_at"]).total_seconds()

        stats = {
            "session_id": session_id,
            "duration_seconds": round(duration_seconds, 1),
            "frames_processed": session_data["frame_count"],
            "fps": round(session_data["frame_count"] / duration_seconds, 1) if duration_seconds > 0 else 0,
            "mdr_detections": len(session_data["mdr_detections"]),
            "contacts_detected": contact_count,
            "alerts_generated": len(session_data["alerts"]),
            "avg_frame_time_ms": round(session_data["performance"]["total_time_ms"] / max(1, session_data["frame_count"]), 2),
        }

        logger.info(
            "✓ Session cleanup: %s | duration=%.1fs | frames=%d | fps=%.1f | mdr=%d | contacts=%d | alerts=%d",
            session_id, stats["duration_seconds"], stats["frames_processed"],
            stats["fps"], stats["mdr_detections"], stats["contacts_detected"], stats["alerts_generated"]
        )

        return stats

    except Exception as exc:
        logger.error("cleanup_live_session error: %s", exc)
        return {}


def get_session_info(session_id: str) -> Optional[Dict]:
    """Get current session information."""
    return _active_sessions.get(session_id)


# ────────────────────────────────────────────────────────────────────
# REAL-TIME FRAME PROCESSING
# ────────────────────────────────────────────────────────────────────

def process_live_frame(
    frame_bgr: np.ndarray,
    session_id: str,
    frame_index: int = 0,
) -> Dict:
    """
    Process a single video frame for MDR patient detection and contact tracking.

    Parameters
    ----------
    frame_bgr : OpenCV frame (BGR format)
    session_id : unique session identifier
    frame_index : frame number for statistics

    Returns
    -------
    Dict with detection results, contacts, and alerts.
    """
    start_time = time.time()

    try:
        if session_id not in _active_sessions:
            return {"error": "Session not found"}

        session_data = _active_sessions[session_id]
        session_data["frame_count"] += 1

        results = {
            "frame_index": frame_index,
            "timestamp": datetime.utcnow().isoformat(),
            "session_id": session_id,
            "detections": [],
            "mdr_detected": [],
            "active_contacts": [],
            "new_alerts": [],
            "processing_time_ms": 0.0,
        }

        # ── STEP 1: Person detection ─────────────────────────────────────────
        detections = detect_persons(frame_bgr)
        results["person_count"] = len(detections)

        if len(detections) == 0:
            results["processing_time_ms"] = round((time.time() - start_time) * 1000, 2)
            return results

        detected_persons = []

        for idx, det in enumerate(detections):
            x1, y1, x2, y2, conf = det
            
            # Extract person crop from the frame to speed up MTCNN
            # We add a small margin and ensure bounds are within frame
            h, w = frame_bgr.shape[:2]
            cx1, cy1 = max(0, int(x1)), max(0, int(y1))
            cx2, cy2 = min(w, int(x2)), min(h, int(y2))
            
            embedding = None
            if cx2 > cx1 and cy2 > cy1:
                # Use the full YOLO crop. It's already much smaller than the full frame,
                # and this ensures we don't accidentally cut off the person's face.
                person_crop = frame_bgr[cy1:cy2, cx1:cx2]
                
                # Run MTCNN on the person crop
                crop_embeddings = extract_face_from_frame(person_crop)
                if crop_embeddings:
                    embedding = crop_embeddings[0] # Take the first face found in this bounding box
            
            detection_info = {
                "track_id": f"T{idx}_{frame_index}",
                "bbox": (int(x1), int(y1), int(x2), int(y2)),
                "confidence": float(conf),
                "is_mdr": False,
                "matched_patient": None,
            }

            # Try to match face if embedding available
            if embedding is not None:
                try:
                    match = match_embedding_to_patient(
                        embedding,
                        threshold=0.92,
                        ward_filter=session_data["ward"],
                    )
                    if match:
                        detection_info["is_mdr"] = True
                        detection_info["matched_patient"] = {
                            "patient_id": match["patient_id"],
                            "name": match["name"],
                            "ward": match["ward"],
                            "confidence": match["confidence"],
                        }

                        # Log MDR detection
                        session_data["mdr_detections"].append({
                            "frame": frame_index,
                            "patient_name": match["name"],
                            "timestamp": datetime.utcnow(),
                        })

                        # Generate MDR detection alert (if enabled)
                        try:
                            from services.notification_service import broadcast_mdr_detection_to_role
                            notified = broadcast_mdr_detection_to_role(
                                match["patient_id"],
                                match["name"],
                                ward=session_data["ward"],
                                camera_id=session_data["camera_id"],
                                socketio=socketio,
                            )
                            if notified > 0:
                                logger.info("MDR Detection alert sent to %d users", notified)
                        except Exception as exc:
                            logger.debug("MDR alert notification error: %s", exc)
                        
                        # Also call the standard alert coordinator for database persistence
                        generate_mdr_detection_alert(
                            session_id,
                            match["patient_id"],
                            match["name"],
                            ward=session_data["ward"],
                            camera_id=session_data["camera_id"],
                        )

                        _performance_stats["mdr_matches"] += 1
                except Exception as exc:
                    logger.debug("Face matching error: %s", exc)

            detected_persons.append(detection_info)
            results["detections"].append(detection_info)
            results["mdr_detected"].append(detection_info) if detection_info["is_mdr"] else None

        _performance_stats["detections"] += len(detections)

        # ── STEP 3: Contact detection (when 2+ people) ─────────────────────
        mdr_persons = [p for p in detected_persons if p["is_mdr"] and p["matched_patient"]]

        if len(detected_persons) >= 2 and mdr_persons:
            contact_results = _detect_contacts(
                session_id,
                frame_index,
                frame_bgr.shape,
                mdr_persons,
                detected_persons,
                session_data,
            )
            results["active_contacts"] = contact_results["active_contacts"]
            results["new_alerts"].extend(contact_results["new_alerts"])

        # Update performance metrics
        frame_time_ms = (time.time() - start_time) * 1000
        session_data["performance"]["total_time_ms"] += frame_time_ms
        session_data["performance"]["min_frame_time_ms"] = min(
            session_data["performance"]["min_frame_time_ms"], frame_time_ms
        )
        session_data["performance"]["max_frame_time_ms"] = max(
            session_data["performance"]["max_frame_time_ms"], frame_time_ms
        )

        results["processing_time_ms"] = round(frame_time_ms, 2)

        # Update global stats
        _performance_stats["total_frames"] += 1
        _performance_stats["avg_frame_time_ms"] = (
            (_performance_stats["avg_frame_time_ms"] * (_performance_stats["total_frames"] - 1) + frame_time_ms)
            / _performance_stats["total_frames"]
        )

        return results

    except Exception as exc:
        logger.error("process_live_frame error: %s", exc)
        return {
            "error": str(exc),
            "frame_index": frame_index,
            "processing_time_ms": round((time.time() - start_time) * 1000, 2),
        }


def _detect_contacts(
    session_id: str,
    frame_index: int,
    frame_shape: Tuple,
    mdr_persons: List[Dict],
    all_persons: List[Dict],
    session_data: Dict,
) -> Dict:
    """
    Detect contacts between MDR patients and other persons.
    Calculate distance, duration, and generate alerts.
    """
    try:
        active_contacts = []
        new_alerts = []

        from services.risk_service import predict_risk
        from services.threshold_service import get_effective_thresholds

        thresholds = get_effective_thresholds(ward=session_data["ward"])

        for mdr_person in mdr_persons:
            mdr_patient = mdr_person["matched_patient"]
            mdr_id = mdr_person["track_id"]

            for other_person in all_persons:
                if other_person["track_id"] == mdr_id or other_person["is_mdr"]:
                    continue

                # Calculate distance
                dist_pixels = _bbox_distance_pixels(
                    mdr_person["bbox"],
                    other_person["bbox"],
                )
                dist_meters = _pixels_to_meters(dist_pixels, frame_shape)

                # Check if close enough to track
                if dist_meters > 10.0:  # Arbitrary far distance
                    continue

                contact_key = f"{mdr_id}#{other_person['track_id']}"

                # Register contact
                contact_data = detect_contact(
                    session_id,
                    mdr_patient["patient_id"],
                    mdr_patient["name"],
                    other_person["track_id"],
                    dist_meters,
                    frame_index,
                    ward=session_data["ward"],
                    camera_id=session_data["camera_id"],
                )

                if not contact_data:
                    continue

                # Check thresholds
                duration_seconds = (contact_data["last_seen_time"] - contact_data["start_time"]).total_seconds()

                # Predict risk
                risk_features = {
                    "contact_duration_seconds": duration_seconds,
                    "distance_meters": dist_meters,
                    "mask_status": 0,
                    "zone_multiplier": 1.0,
                    "mdr_patient_present": 1,
                    "repeated_contact_count": contact_data["frame_count"],
                    "same_room_duration": duration_seconds,
                    "ventilation_score": 0.5,
                }

                try:
                    risk_pred = predict_risk(risk_features)
                    risk_score = float(risk_pred.get("risk_score", 0.5))
                except Exception as exc:
                    logger.debug("Risk prediction error: %s", exc)
                    risk_score = 0.5

                # Check if should alert
                should_alert, check_result = check_contact_thresholds(
                    session_id,
                    contact_key,
                    risk_score,
                    fps=30.0,
                )
                
                # Fetch risk level and SHAP reasons from prediction
                risk_level = risk_pred.get("risk_level", "Medium")
                shap_reasons = risk_pred.get("shap_reasons", [])

                active_contacts.append({
                    "contact_key": contact_key,
                    "mdr_patient": mdr_patient["name"],
                    "other_person": other_person["track_id"],
                    "duration_seconds": round(duration_seconds, 1),
                    "distance_meters": round(dist_meters, 2),
                    "risk_score": round(risk_score, 4),
                    "should_alert": should_alert,
                })

                if should_alert and not contact_data.get("alerted"):
                    # Generate alert
                    alert_success = generate_contact_alert(
                        session_id,
                        contact_key,
                        mdr_patient["patient_id"],
                        mdr_patient["name"],
                        other_person["track_id"],
                        duration_seconds,
                        contact_data["min_distance"],
                        risk_score,
                        risk_level=risk_level,
                        shap_reasons=shap_reasons,
                        ward=session_data["ward"],
                        camera_id=session_data["camera_id"],
                    )

                    if alert_success:
                        mark_contact_alerted(session_id, contact_key)
                        _performance_stats["alerts_generated"] += 1
                        
                        # Broadcast to admin and doctor users
                        try:
                            from services.notification_service import broadcast_contact_alert_to_role
                            notified = broadcast_contact_alert_to_role(
                                mdr_patient["name"],
                                other_person["track_id"],
                                duration_seconds,
                                contact_data["min_distance"],
                                risk_score,
                                risk_level=risk_level,
                                ward=session_data["ward"],
                                socketio=socketio,
                            )
                            logger.info("Contact alert sent to %d users", notified)
                        except Exception as exc:
                            logger.debug("Contact alert broadcast error: %s", exc)

                        new_alerts.append({
                            "type": "high_risk_contact",
                            "message": f"High-risk contact: {mdr_patient['name']} with {other_person['track_id']}",
                            "duration_seconds": round(duration_seconds, 1),
                            "distance_meters": round(dist_meters, 2),
                            "risk_score": risk_score,
                        })

                        # Save to database
                        try:
                            save_contact_to_db(
                                mdr_patient["patient_id"],
                                mdr_patient["name"],
                                other_person["track_id"],
                                duration_seconds,
                                contact_data["min_distance"],
                                contact_data["avg_distance"],
                                risk_score,
                                ward=session_data["ward"],
                                camera_id=session_data["camera_id"],
                            )
                        except Exception as exc:
                            logger.debug("Contact DB save error: %s", exc)

        _performance_stats["contacts_detected"] += len(active_contacts)

        return {
            "active_contacts": active_contacts,
            "new_alerts": new_alerts,
        }

    except Exception as exc:
        logger.error("_detect_contacts error: %s", exc)
        return {"active_contacts": [], "new_alerts": []}


def _bbox_distance_pixels(b1: Tuple, b2: Tuple) -> float:
    """Calculate Euclidean distance between two bounding box centroids."""
    def centroid(bbox):
        return ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)

    c1 = centroid(b1)
    c2 = centroid(b2)
    return ((c1[0] - c2[0]) ** 2 + (c1[1] - c2[1]) ** 2) ** 0.5


def _pixels_to_meters(pixel_distance: float, frame_shape: Tuple, calib_distance_m: float = 2.0) -> float:
    """
    Rough conversion from pixels to meters.
    Assumes a calibration distance and frame width.
    For accuracy, use camera calibration or depth sensors.
    """
    try:
        frame_height, frame_width = frame_shape[:2]
        # Rough assumption: 2 meters = half frame width
        pixels_per_meter = frame_width / (2 * calib_distance_m)
        return pixel_distance / pixels_per_meter
    except Exception:
        # Fallback: rough estimate
        return pixel_distance / 100.0


# ────────────────────────────────────────────────────────────────────
# PERFORMANCE MONITORING
# ────────────────────────────────────────────────────────────────────

def get_system_performance_stats() -> Dict:
    """Get overall system performance statistics."""
    try:
        return {
            **_performance_stats,
            "active_sessions": len(_active_sessions),
            "face_recognition_cache": get_performance_stats(),
        }
    except Exception as exc:
        logger.error("get_system_performance_stats error: %s", exc)
        return {}


def reset_performance_stats():
    """Reset performance counters."""
    global _performance_stats
    _performance_stats = {
        "total_frames": 0,
        "avg_frame_time_ms": 0.0,
        "detections": 0,
        "mdr_matches": 0,
        "contacts_detected": 0,
        "alerts_generated": 0,
    }
    logger.info("Performance stats reset")
