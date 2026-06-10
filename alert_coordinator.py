"""
services/alert_coordinator.py — Centralized alert generation and management.
Coordinates alerts triggered by contact detection, risk scoring, and duration thresholds.
Prevents alert flooding with intelligent deduplication and cooldown.
"""

import logging
from typing import Dict, Optional, List
from datetime import datetime, timedelta
from collections import defaultdict

from app import mongo, socketio
from services.alert_service import trigger_alert

logger = logging.getLogger(__name__)

# Alert tracking: prevent flooding for same contact pairs
_alert_cooldown_map: Dict[str, datetime] = {}
_DEFAULT_COOLDOWN_SECONDS = 300  # 5 minutes

# Alert history per session
_session_alert_history: Dict[str, List[dict]] = defaultdict(list)


# ────────────────────────────────────────────────────────────────────
# ALERT GENERATION COORDINATORS
# ────────────────────────────────────────────────────────────────────

def generate_contact_alert(
    session_id: str,
    contact_key: str,
    mdr_patient_id: str,
    mdr_patient_name: str,
    other_person_id: str,
    duration_seconds: float,
    min_distance_meters: float,
    risk_score: float,
    risk_level: str = "Medium",
    shap_reasons: list = None,
    ward: str = "general_ward",
    camera_id: str = "cam_01",
) -> bool:
    """
    Generate an alert for a high-risk contact between MDR patient and another person.
    Implements cooldown to prevent alert spam for same contact pairs.
    
    Parameters
    ----------
    session_id : livestream session ID
    contact_key : unique identifier for contact pair
    mdr_patient_id : MongoDB ObjectId of MDR patient
    mdr_patient_name : display name
    other_person_id : tracking ID of other person
    duration_seconds : contact duration
    min_distance_meters : minimum distance during contact
    risk_score : ML risk score (0-1)
    risk_level : categorized risk level (Low/Medium/High/Critical)
    ward : ward identifier
    camera_id : camera identifier
    
    Returns
    -------
    True if alert was generated, False if suppressed by cooldown.
    """
    try:
        # Use contact key for cooldown to allow re-alerting on different contacts
        cooldown_key = f"{session_id}#{contact_key}"

        # Check cooldown
        if cooldown_key in _alert_cooldown_map:
            last_alert = _alert_cooldown_map[cooldown_key]
            time_since_alert = (datetime.utcnow() - last_alert).total_seconds()
            if time_since_alert < _DEFAULT_COOLDOWN_SECONDS:
                logger.debug(
                    "Alert suppressed by cooldown: %s (%.1f/%.0f seconds)",
                    cooldown_key,
                    time_since_alert,
                    _DEFAULT_COOLDOWN_SECONDS,
                )
                return False

        # Build alert message
        severity = _get_severity_level(risk_score, risk_level, duration_seconds, min_distance_meters)
        reasons_str = f" | Reasons: {', '.join(shap_reasons)}" if shap_reasons else ""
        message = (
            f"{severity}: {mdr_patient_name} in close contact with Person {other_person_id} | "
            f"Duration {duration_seconds:.0f}s | Distance {min_distance_meters:.1f}m | "
            f"Risk {risk_score:.1%}{reasons_str}"
        )

        # Trigger the alert
        extra_data = {
            "session_id": session_id,
            "mdr_patient_id": str(mdr_patient_id),
            "mdr_patient_name": mdr_patient_name,
            "other_person_id": other_person_id,
            "duration_seconds": round(duration_seconds, 1),
            "min_distance_meters": round(min_distance_meters, 2),
            "risk_score": round(risk_score, 4),
            "risk_level": risk_level,
            "shap_reasons": shap_reasons or [],
            "ward": ward,
            "camera_id": camera_id,
            "contact_key": contact_key,
            "severity": severity,
        }

        success = trigger_alert(
            alert_type="high_risk_contact",
            entity_key=cooldown_key,
            message=message,
            risk_score=risk_score,
            extra=extra_data,
            socketio=socketio,
            cooldown_seconds=_DEFAULT_COOLDOWN_SECONDS,
        )

        if success:
            # Mark cooldown
            _alert_cooldown_map[cooldown_key] = datetime.utcnow()
            
            # Log to session history
            _session_alert_history[session_id].append({
                "type": "high_risk_contact",
                "timestamp": datetime.utcnow(),
                "contact_key": contact_key,
                "message": message,
                "risk_score": risk_score,
            })

            logger.warning(
                "ALERT GENERATED: %s ↔ %s | duration=%.1fs | dist=%.2fm | risk=%.2f",
                mdr_patient_name, other_person_id, duration_seconds, min_distance_meters, risk_score
            )
            return True

        return False

    except Exception as exc:
        logger.error("generate_contact_alert error: %s", exc)
        return False


def generate_mdr_detection_alert(
    session_id: str,
    patient_id: str,
    patient_name: str,
    ward: str = "general_ward",
    camera_id: str = "cam_01",
) -> bool:
    """
    Generate alert when MDR patient is detected (optional, depends on configuration).
    """
    try:
        cooldown_key = f"{session_id}#mdr_detection#{patient_id}"

        # Check cooldown (longer for detection alerts)
        if cooldown_key in _alert_cooldown_map:
            last_alert = _alert_cooldown_map[cooldown_key]
            cooldown_secs = 600  # 10 minutes for MDR detection
            if (datetime.utcnow() - last_alert).total_seconds() < cooldown_secs:
                return False

        message = f"MDR Patient Detected: {patient_name} in {ward}"

        success = trigger_alert(
            alert_type="mdr_detected",
            entity_key=cooldown_key,
            message=message,
            risk_score=1.0,
            extra={
                "patient_id": str(patient_id),
                "patient_name": patient_name,
                "ward": ward,
                "camera_id": camera_id,
            },
            socketio=socketio,
            cooldown_seconds=600,
        )

        if success:
            _alert_cooldown_map[cooldown_key] = datetime.utcnow()
            _session_alert_history[session_id].append({
                "type": "mdr_detected",
                "timestamp": datetime.utcnow(),
                "patient_id": patient_id,
                "message": message,
            })

        return success

    except Exception as exc:
        logger.error("generate_mdr_detection_alert error: %s", exc)
        return False


def generate_prolonged_contact_alert(
    session_id: str,
    contact_key: str,
    mdr_patient_name: str,
    other_person_id: str,
    duration_seconds: float,
    min_distance_meters: float,
) -> bool:
    """
    Generate alert when contact duration exceeds threshold significantly.
    """
    try:
        cooldown_key = f"{session_id}#prolonged#{contact_key}"

        # Check if already alerted recently
        if cooldown_key in _alert_cooldown_map:
            if (datetime.utcnow() - _alert_cooldown_map[cooldown_key]).total_seconds() < 600:
                return False

        message = (
            f"PROLONGED CONTACT: {mdr_patient_name} has been in close proximity to "
            f"Person {other_person_id} for {duration_seconds:.0f} seconds (distance: {min_distance_meters:.1f}m)"
        )

        success = trigger_alert(
            alert_type="prolonged_contact",
            entity_key=cooldown_key,
            message=message,
            risk_score=0.8,
            extra={
                "contact_key": contact_key,
                "duration_seconds": round(duration_seconds, 1),
                "distance_meters": round(min_distance_meters, 2),
            },
            socketio=socketio,
            cooldown_seconds=600,
        )

        if success:
            _alert_cooldown_map[cooldown_key] = datetime.utcnow()

        return success

    except Exception as exc:
        logger.error("generate_prolonged_contact_alert error: %s", exc)
        return False


# ────────────────────────────────────────────────────────────────────
# SEVERITY DETERMINATION
# ────────────────────────────────────────────────────────────────────

def _get_severity_level(
    risk_score: float,
    risk_level: str,
    duration_seconds: float,
    distance_meters: float,
) -> str:
    """
    Determine alert severity based on ML risk level and physical factors.
    """
    if risk_level == "Critical" or (risk_score > 0.85 and duration_seconds > 60 and distance_meters < 1.0):
        return "🔴 CRITICAL"
    elif risk_level == "High" or (risk_score > 0.70 and duration_seconds > 30):
        return "🟠 HIGH"
    elif risk_level == "Medium" or risk_score > 0.50:
        return "🟡 MEDIUM"
    else:
        return "🟢 LOW"


# ────────────────────────────────────────────────────────────────────
# ALERT HISTORY & ANALYTICS
# ────────────────────────────────────────────────────────────────────

def get_session_alert_history(session_id: str, limit: int = 50) -> List[dict]:
    """Get alert history for a session."""
    try:
        history = _session_alert_history.get(session_id, [])
        return sorted(history, key=lambda x: x["timestamp"], reverse=True)[:limit]
    except Exception as exc:
        logger.error("get_session_alert_history error: %s", exc)
        return []


def clear_session_history(session_id: str):
    """Clear alert history for a session."""
    _session_alert_history.pop(session_id, None)


def get_alert_statistics() -> dict:
    """Get system-wide alert statistics."""
    try:
        total_alerts = mongo.db.alerts.count_documents({})
        high_risk_alerts = mongo.db.alerts.count_documents({"type": "high_risk_contact"})
        last_24h = mongo.db.alerts.count_documents({
            "timestamp": {"$gte": datetime.utcnow() - timedelta(hours=24)}
        })

        return {
            "total_alerts": total_alerts,
            "high_risk_alerts": high_risk_alerts,
            "alerts_last_24h": last_24h,
            "active_sessions": len(_session_alert_history),
            "cooldown_entries": len(_alert_cooldown_map),
        }
    except Exception as exc:
        logger.error("get_alert_statistics error: %s", exc)
        return {}


def cleanup_stale_cooldowns(older_than_minutes: int = 60):
    """
    Remove old cooldown entries to free memory.
    Called periodically during system maintenance.
    """
    try:
        cutoff_time = datetime.utcnow() - timedelta(minutes=older_than_minutes)
        stale_keys = [
            key for key, ts in _alert_cooldown_map.items()
            if ts < cutoff_time
        ]

        for key in stale_keys:
            del _alert_cooldown_map[key]

        if stale_keys:
            logger.info("Cleaned up %d stale cooldown entries", len(stale_keys))

        return len(stale_keys)
    except Exception as exc:
        logger.error("cleanup_stale_cooldowns error: %s", exc)
        return 0


# ────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ────────────────────────────────────────────────────────────────────

def set_cooldown_seconds(seconds: int) -> bool:
    """Update global alert cooldown."""
    try:
        global _DEFAULT_COOLDOWN_SECONDS
        if seconds < 10 or seconds > 3600:
            logger.warning("Cooldown out of range: %d seconds", seconds)
            return False
        _DEFAULT_COOLDOWN_SECONDS = seconds
        logger.info("Alert cooldown updated to %d seconds", seconds)
        return True
    except Exception as exc:
        logger.error("set_cooldown_seconds error: %s", exc)
        return False


def get_cooldown_seconds() -> int:
    """Get current alert cooldown setting."""
    return _DEFAULT_COOLDOWN_SECONDS
