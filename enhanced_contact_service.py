"""
services/enhanced_contact_service.py — Real-time contact detection and tracking.
Tracks proximity between MDR patients and other detected persons.
Calculates duration, distance, and risk scores for each contact pair.
Generates alerts based on duration and risk thresholds.
"""

import logging
import time
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
from collections import defaultdict

from app import mongo

logger = logging.getLogger(__name__)

# ── Per-stream session contact tracking ────────────────────────────
# Structure: {session_id: {contact_key: {"start": time, "count": int, "distances": [...], ...}}}
_active_contacts: Dict[str, Dict[str, dict]] = {}

# Thresholds for alert generation (can be overridden per ward/patient)
_DEFAULT_THRESHOLDS = {
    "contact_duration_seconds":10,    # Alert if close for > 10 seconds
    "contact_distance_meters": 2.0,     # Alert if closer than 2 meters
    "high_risk_score": 0.61,            # Risk score threshold (0-1)
    "repeated_contact_threshold": 3,    # Alert after this many separate contacts
}

# Contact detection parameters
_CONTACT_PARAMS = {
    "min_tracking_frames": 5,           # Need 5+ frames to confirm a contact
    "distance_buffer_meters": 0.3,      # Buffer around threshold distance
    "proximity_check_interval_ms": 100, # Check proximity every 100ms
}


# ────────────────────────────────────────────────────────────────────
# SESSION INITIALIZATION & CLEANUP
# ────────────────────────────────────────────────────────────────────

def init_session(session_id: str) -> dict:
    """Initialize contact tracking for a new stream session."""
    try:
        if session_id not in _active_contacts:
            _active_contacts[session_id] = {}
        logger.info("Contact session initialized: %s", session_id)
        return _active_contacts[session_id]
    except Exception as exc:
        logger.error("init_session error: %s", exc)
        return {}


def cleanup_session(session_id: str) -> int:
    """
    Cleanup and archive contacts from a ended session.
    Returns count of contacts processed.
    """
    try:
        if session_id not in _active_contacts:
            return 0

        contacts_count = len(_active_contacts[session_id])
        _active_contacts.pop(session_id, None)
        logger.info("Contact session cleaned up: %s (%d contacts)", session_id, contacts_count)
        return contacts_count
    except Exception as exc:
        logger.error("cleanup_session error: %s", exc)
        return 0


def get_session_contacts(session_id: str) -> Dict[str, dict]:
    """Get current contacts for a session."""
    return _active_contacts.get(session_id, {})


# ────────────────────────────────────────────────────────────────────
# CONTACT DETECTION & TRACKING
# ────────────────────────────────────────────────────────────────────

def detect_contact(
    session_id: str,
    mdr_patient_id: str,
    mdr_patient_name: str,
    other_person_id: str,
    distance_meters: float,
    frame_index: int,
    ward: str = "general_ward",
    camera_id: str = "cam_01",
) -> Optional[Dict]:
    """
    Track a potential contact between an MDR patient and another person.
    Called for each frame where they are within proximity.
    
    Parameters
    ----------
    session_id : stream session ID
    mdr_patient_id : ObjectId of MDR patient
    mdr_patient_name : display name
    other_person_id : tracker ID of other person
    distance_meters : current distance in meters
    frame_index : frame number in stream
    ward : ward identifier
    camera_id : camera identifier
    
    Returns
    -------
    Contact dict if threshold exceeded, None otherwise.
    """
    try:
        if session_id not in _active_contacts:
            init_session(session_id)

        contacts = _active_contacts[session_id]
        contact_key = f"{mdr_patient_id}#{other_person_id}"

        # Initialize contact if new
        if contact_key not in contacts:
            contacts[contact_key] = {
                "mdr_patient_id": str(mdr_patient_id),
                "mdr_patient_name": mdr_patient_name,
                "other_person_id": other_person_id,
                "ward": ward,
                "camera_id": camera_id,
                "start_frame": frame_index,
                "start_time": datetime.utcnow(),
                "last_seen_frame": frame_index,
                "last_seen_time": datetime.utcnow(),
                "distances": [distance_meters],
                "frame_count": 1,
                "min_distance": distance_meters,
                "max_distance": distance_meters,
                "avg_distance": distance_meters,
                "alerted": False,
                "alert_count": 0,
            }
        else:
            # Update existing contact
            contact = contacts[contact_key]
            contact["last_seen_frame"] = frame_index
            contact["last_seen_time"] = datetime.utcnow()
            contact["distances"].append(distance_meters)
            contact["frame_count"] += 1
            contact["min_distance"] = min(contact["min_distance"], distance_meters)
            contact["max_distance"] = max(contact["max_distance"], distance_meters)
            contact["avg_distance"] = sum(contact["distances"]) / len(contact["distances"])

        # Return the contact data for further processing
        return contacts[contact_key]

    except Exception as exc:
        logger.error("detect_contact error: %s", exc)
        return None


def get_contact_duration(session_id: str, contact_key: str) -> float:
    """Get duration of a contact in seconds."""
    try:
        if session_id not in _active_contacts:
            return 0.0
        contact = _active_contacts[session_id].get(contact_key)
        if not contact:
            return 0.0
        return (contact["last_seen_time"] - contact["start_time"]).total_seconds()
    except Exception as exc:
        logger.error("get_contact_duration error: %s", exc)
        return 0.0


def check_contact_thresholds(
    session_id: str,
    contact_key: str,
    risk_score: float = 0.0,
    fps: float = 30.0,
) -> Tuple[bool, Dict]:
    """
    Check if a contact exceeds alert thresholds.
    
    Parameters
    ----------
    session_id : stream session
    contact_key : contact identifier
    risk_score : ML-calculated risk score (0-1)
    fps : frames per second for duration calculation
    
    Returns
    -------
    (should_alert: bool, contact_data: dict)
    """
    try:
        if session_id not in _active_contacts:
            return False, {}

        contact = _active_contacts[session_id].get(contact_key)
        if not contact:
            return False, {}

        # Calculate metrics
        duration_seconds = get_contact_duration(session_id, contact_key)
        avg_distance = contact["avg_distance"]
        min_distance = contact["min_distance"]

        # Get thresholds (from config or defaults)
        thresholds = _get_thresholds(contact["ward"])
        duration_threshold = thresholds["contact_duration_seconds"]
        distance_threshold = thresholds["contact_distance_meters"]
        risk_threshold = thresholds["high_risk_score"]

        # Check if thresholds exceeded
        duration_exceeded = duration_seconds > duration_threshold
        distance_exceeded = min_distance < distance_threshold
        risk_exceeded = risk_score > risk_threshold

        should_alert = (duration_exceeded or distance_exceeded) and risk_exceeded

        result = {
            "contact_key": contact_key,
            "duration_seconds": round(duration_seconds, 1),
            "min_distance_meters": round(min_distance, 2),
            "avg_distance_meters": round(avg_distance, 2),
            "risk_score": round(risk_score, 4),
            "duration_exceeded": duration_exceeded,
            "distance_exceeded": distance_exceeded,
            "risk_exceeded": risk_exceeded,
            "should_alert": should_alert,
            "contact_data": contact,
        }

        logger.debug(
            "Contact threshold check: %s | duration=%.1fs(%.1fs) dist=%.2fm(%.2fm) risk=%.2f(%.2f) | alert=%s",
            contact_key,
            duration_seconds, duration_threshold,
            min_distance, distance_threshold,
            risk_score, risk_threshold,
            should_alert,
        )

        return should_alert, result

    except Exception as exc:
        logger.error("check_contact_thresholds error: %s", exc)
        return False, {}


# ────────────────────────────────────────────────────────────────────
# CONTACT PERSISTENCE (Save to MongoDB)
# ────────────────────────────────────────────────────────────────────

def save_contact_to_db(
    mdr_patient_id: str,
    mdr_patient_name: str,
    other_person_id: str,
    duration_seconds: float,
    min_distance_meters: float,
    avg_distance_meters: float,
    risk_score: float,
    ward: str = "general_ward",
    camera_id: str = "cam_01",
    risk_level: str = "Medium",
    shap_reasons: List[str] = None,
) -> Optional[str]:
    """
    Persist a contact event to MongoDB.
    
    Returns
    -------
    Contact ID (_id) or None on failure.
    """
    try:
        from models.contact_model import Contact

        contact = Contact.create(
            person_a_id=str(mdr_patient_id),
            person_b_id=other_person_id,
            person_b_is_mdr=False,  # The other person is NOT MDR patient
            duration_seconds=duration_seconds,
            distance_meters=min_distance_meters,
            mask_status=0,  # Could be enhanced with mask detection
            zone=ward,
            zone_multiplier=1.0,
            repeated_count=1,  # Could track repeated contacts
            same_room_duration=duration_seconds,
            ventilation_score=0.5,  # Could be dynamic
            risk_score=risk_score,
            risk_level=risk_level,
            shap_reasons=shap_reasons or [],
            camera_id=camera_id,
        )

        if contact:
            logger.info(
                "Contact saved to DB: %s ↔ %s | duration=%.1fs | dist=%.2fm | risk=%.3f",
                mdr_patient_name, other_person_id, duration_seconds, min_distance_meters, risk_score
            )
            return contact.id
        return None
    except Exception as exc:
        logger.error("save_contact_to_db error: %s", exc)
        return None


# ────────────────────────────────────────────────────────────────────
# THRESHOLD MANAGEMENT
# ────────────────────────────────────────────────────────────────────

def _get_thresholds(ward: str = "general_ward") -> Dict:
    """Get alert thresholds for a ward (from DB or defaults)."""
    try:
        from services.threshold_service import get_effective_thresholds
        thresholds = get_effective_thresholds(ward=ward)
        # Merge with defaults to ensure all keys present
        result = {**_DEFAULT_THRESHOLDS, **thresholds}
        return result
    except Exception as exc:
        logger.debug("_get_thresholds using defaults: %s", exc)
        return _DEFAULT_THRESHOLDS


def set_default_thresholds(**kwargs) -> bool:
    """Update default thresholds."""
    try:
        global _DEFAULT_THRESHOLDS
        allowed_keys = {
            "contact_duration_seconds",
            "contact_distance_meters",
            "high_risk_score",
            "repeated_contact_threshold",
        }
        for key, value in kwargs.items():
            if key in allowed_keys:
                _DEFAULT_THRESHOLDS[key] = value
        logger.info("Default thresholds updated: %s", _DEFAULT_THRESHOLDS)
        return True
    except Exception as exc:
        logger.error("set_default_thresholds error: %s", exc)
        return False


# ────────────────────────────────────────────────────────────────────
# STATISTICS & MONITORING
# ────────────────────────────────────────────────────────────────────

def get_session_stats(session_id: str) -> Dict:
    """Get statistics for a contact session."""
    try:
        if session_id not in _active_contacts:
            return {}

        contacts = _active_contacts[session_id]
        total_contacts = len(contacts)
        alertable_contacts = sum(1 for c in contacts.values() if not c.get("alerted"))

        return {
            "session_id": session_id,
            "total_active_contacts": total_contacts,
            "alertable_contacts": alertable_contacts,
            "contacts": {
                key: {
                    "mdr_patient": value["mdr_patient_name"],
                    "other_person": value["other_person_id"],
                    "duration_seconds": round((value["last_seen_time"] - value["start_time"]).total_seconds(), 1),
                    "min_distance_meters": round(value["min_distance"], 2),
                    "alerted": value["alerted"],
                }
                for key, value in contacts.items()
            }
        }
    except Exception as exc:
        logger.error("get_session_stats error: %s", exc)
        return {}


def get_all_sessions_count() -> int:
    """Get count of active sessions."""
    return len(_active_contacts)


# ────────────────────────────────────────────────────────────────────
# CLEANUP & ARCHIVAL
# ────────────────────────────────────────────────────────────────────

def mark_contact_alerted(session_id: str, contact_key: str) -> bool:
    """Mark a contact as having generated an alert."""
    try:
        if session_id not in _active_contacts:
            return False
        if contact_key not in _active_contacts[session_id]:
            return False
        
        _active_contacts[session_id][contact_key]["alerted"] = True
        _active_contacts[session_id][contact_key]["alert_count"] += 1
        return True
    except Exception as exc:
        logger.error("mark_contact_alerted error: %s", exc)
        return False


def prune_stale_contacts(session_id: str, stale_after_seconds: int = 60) -> int:
    """
    Remove contacts that haven't been seen recently.
    Called periodically during live streaming.
    
    Returns
    -------
    Count of pruned contacts.
    """
    try:
        if session_id not in _active_contacts:
            return 0

        contacts = _active_contacts[session_id]
        now = datetime.utcnow()
        stale_keys = []

        for key, contact in contacts.items():
            age = (now - contact["last_seen_time"]).total_seconds()
            if age > stale_after_seconds:
                stale_keys.append(key)

        for key in stale_keys:
            del contacts[key]

        if stale_keys:
            logger.debug("Pruned %d stale contacts from session %s", len(stale_keys), session_id)

        return len(stale_keys)
    except Exception as exc:
        logger.error("prune_stale_contacts error: %s", exc)
        return 0
