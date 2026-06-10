"""
services/notification_service.py — Smart notification system for alerts.
Broadcasts alerts to admin and doctor users via SocketIO with role-based filtering.
"""

import logging
from typing import List, Dict, Optional
from datetime import datetime
from flask_socketio import SocketIO, emit, disconnect
from bson import ObjectId

logger = logging.getLogger(__name__)

# Track active user sessions by role
_user_sessions: Dict[str, List[str]] = {
    "admin": [],
    "super_admin": [],
    "doctor": [],
    "infection_control_officer": [],
    "ward_admin": [],
}


def register_user_session(session_id: str, user_id: str, user_role: str):
    """Register a user session for alert notifications."""
    try:
        if user_role in _user_sessions:
            if session_id not in _user_sessions[user_role]:
                _user_sessions[user_role].append(session_id)
                logger.debug("User registered for alerts: user_id=%s, role=%s, session=%s", user_id, user_role, session_id)
    except Exception as exc:
        logger.error("register_user_session error: %s", exc)


def unregister_user_session(session_id: str, user_role: str):
    """Unregister a user session when they disconnect."""
    try:
        if user_role in _user_sessions and session_id in _user_sessions[user_role]:
            _user_sessions[user_role].remove(session_id)
            logger.debug("User unregistered from alerts: role=%s, session=%s", user_role, session_id)
    except Exception as exc:
        logger.error("unregister_user_session error: %s", exc)


def broadcast_alert_to_role(
    alert_type: str,
    message: str,
    risk_score: float = 0.0,
    extra: dict = None,
    target_roles: List[str] = None,
    socketio: Optional[SocketIO] = None,
) -> int:
    """
    Broadcast an alert to users with specific roles (admin and doctor by default).
    Returns the number of users notified.
    
    Parameters
    ----------
    alert_type : Type of alert ("high_risk_contact", "mdr_detected", etc.)
    message : Alert message
    risk_score : Risk score (0-1)
    extra : Extra data to include
    target_roles : List of roles to notify (default: ["admin", "super_admin", "doctor"])
    socketio : SocketIO instance
    
    Returns
    -------
    Number of users who received the notification
    """
    try:
        if not socketio:
            return 0
        
        # Default to notifying admins and doctors
        if target_roles is None:
            target_roles = ["admin", "super_admin", "doctor", "infection_control_officer"]
        
        notification_count = 0
        
        for role in target_roles:
            sessions = _user_sessions.get(role, [])
            
            if sessions:
                alert_data = {
                    "type": alert_type,
                    "message": message,
                    "risk_score": round(risk_score, 4),
                    "risk_level": _get_risk_level(risk_score),
                    "severity": _get_severity_from_score(risk_score),
                    "timestamp": datetime.utcnow().isoformat(),
                    "extra": extra or {},
                }
                
                # Emit to each user in this role
                for session_id in sessions:
                    try:
                        socketio.emit(
                            "new_alert",
                            alert_data,
                            room=session_id,
                            namespace="/"
                        )
                        notification_count += 1
                    except Exception as exc:
                        logger.debug("Failed to emit alert to session %s: %s", session_id, exc)
        
        logger.info(
            "Alert broadcast to %d users (%s): %s | risk=%.2f",
            notification_count,
            ",".join(target_roles),
            alert_type,
            risk_score
        )
        
        return notification_count
    
    except Exception as exc:
        logger.error("broadcast_alert_to_role error: %s", exc)
        return 0


def broadcast_mdr_detection_to_role(
    patient_id: str,
    patient_name: str,
    ward: str = "general_ward",
    camera_id: str = "cam_01",
    socketio: Optional[SocketIO] = None,
) -> int:
    """Broadcast MDR detection alert to admin and doctor users."""
    try:
        message = f"🚨 MDR Patient Detected: {patient_name} in {ward} (Camera: {camera_id})"
        
        extra = {
            "patient_id": str(patient_id),
            "patient_name": patient_name,
            "ward": ward,
            "camera_id": camera_id,
            "alert_icon": "🚨",
        }
        
        return broadcast_alert_to_role(
            alert_type="mdr_detected",
            message=message,
            risk_score=1.0,
            extra=extra,
            target_roles=["admin", "super_admin", "doctor", "infection_control_officer", "ward_admin"],
            socketio=socketio,
        )
    
    except Exception as exc:
        logger.error("broadcast_mdr_detection_to_role error: %s", exc)
        return 0


def broadcast_contact_alert_to_role(
    mdr_patient_name: str,
    other_person_id: str,
    duration_seconds: float,
    distance_meters: float,
    risk_score: float,
    risk_level: str = "Medium",
    ward: str = "general_ward",
    socketio: Optional[SocketIO] = None,
) -> int:
    """Broadcast high-risk contact alert to admin and doctor users."""
    try:
        # Determine alert icon based on risk level
        icon = "🔴" if risk_level == "Critical" else "🟠" if risk_level == "High" else "🟡"
        
        message = (
            f"{icon} HIGH-RISK CONTACT ALERT\n"
            f"Patient: {mdr_patient_name}\n"
            f"Contact: Person {other_person_id}\n"
            f"Duration: {duration_seconds:.0f}s | Distance: {distance_meters:.1f}m\n"
            f"Risk Level: {risk_level} ({risk_score:.0%})"
        )
        
        extra = {
            "mdr_patient_name": mdr_patient_name,
            "other_person_id": other_person_id,
            "duration_seconds": round(duration_seconds, 1),
            "distance_meters": round(distance_meters, 2),
            "risk_score": round(risk_score, 4),
            "risk_level": risk_level,
            "ward": ward,
            "alert_icon": icon,
        }
        
        return broadcast_alert_to_role(
            alert_type="high_risk_contact",
            message=message,
            risk_score=risk_score,
            extra=extra,
            target_roles=["admin", "super_admin", "doctor", "infection_control_officer", "ward_admin"],
            socketio=socketio,
        )
    
    except Exception as exc:
        logger.error("broadcast_contact_alert_to_role error: %s", exc)
        return 0


def get_active_user_count(role: str = None) -> int:
    """Get count of active users for a specific role or all roles."""
    try:
        if role:
            return len(_user_sessions.get(role, []))
        return sum(len(sessions) for sessions in _user_sessions.values())
    except Exception as exc:
        logger.error("get_active_user_count error: %s", exc)
        return 0


def get_user_session_info() -> Dict:
    """Get information about active user sessions by role."""
    try:
        return {
            role: len(sessions)
            for role, sessions in _user_sessions.items()
        }
    except Exception as exc:
        logger.error("get_user_session_info error: %s", exc)
        return {}


def _get_risk_level(risk_score: float) -> str:
    """Determine risk level from risk score."""
    if risk_score >= 0.8:
        return "Critical"
    elif risk_score >= 0.6:
        return "High"
    elif risk_score >= 0.4:
        return "Medium"
    else:
        return "Low"


def _get_severity_from_score(risk_score: float) -> str:
    """Map risk score to severity level for UI rendering."""
    if risk_score >= 0.8:
        return "CRITICAL"
    elif risk_score >= 0.6:
        return "HIGH"
    elif risk_score >= 0.4:
        return "MEDIUM"
    else:
        return "LOW"
