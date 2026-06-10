"""
services/alert_service.py — Real-time alert system.
Triggers dashboard alerts, email notifications, and SocketIO pushes.
Implements a per-entity cooldown to avoid alert flooding.
"""

import logging
import smtplib
from datetime import datetime, timedelta
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Dict
from bson import ObjectId

logger = logging.getLogger(__name__)

# ── In-memory cooldown tracker: {entity_key: last_alerted_datetime} ───────────
_cooldown_tracker: Dict[str, datetime] = {}


def _is_on_cooldown(entity_key: str, cooldown_seconds: int = 300) -> bool:
    """Return True if this entity was alerted within the cooldown window."""
    last = _cooldown_tracker.get(entity_key)
    if last and (datetime.utcnow() - last).total_seconds() < cooldown_seconds:
        return True
    return False


def _set_cooldown(entity_key: str):
    """Record the current time as the last alert time for entity_key."""
    _cooldown_tracker[entity_key] = datetime.utcnow()


def trigger_alert(
    alert_type: str,        # "high_risk" | "mdr_detected" | "long_contact"
    entity_key: str,        # unique key for cooldown (e.g. track ID or contact pair)
    message: str,
    risk_score: float = 0.0,
    extra: dict = None,
    socketio=None,
    cooldown_seconds: int = 300,
) -> bool:
    """
    Central alert dispatcher.  Returns True if the alert was sent.

    - Pushes a SocketIO event to admin and doctor users
    - Saves the alert to MongoDB
    - Sends an email (if SMTP configured)
    """
    try:
        if _is_on_cooldown(entity_key, cooldown_seconds):
            logger.debug("Alert suppressed (cooldown): %s", entity_key)
            return False

        _set_cooldown(entity_key)

        alert_doc = {
            "type":       alert_type,
            "entity_key": entity_key,
            "message":    message,
            "risk_score": round(risk_score, 4),
            "extra":      extra or {},
            "timestamp":  datetime.utcnow(),
            "read":       False,
            "status":     "new",
            "acknowledged_at": None,
            "dismissed_at": None,
            "resolved_at": None,
            "escalated_at": None,
        }

        # Persist to MongoDB
        _save_alert(alert_doc)

        # Broadcast to admin and doctor users via notification service
        if socketio:
            from services.notification_service import broadcast_alert_to_role
            notified_count = broadcast_alert_to_role(
                alert_type=alert_type,
                message=message,
                risk_score=risk_score,
                extra=extra or {},
                target_roles=["admin", "super_admin", "doctor", "infection_control_officer", "ward_admin"],
                socketio=socketio,
            )
            logger.info("Alert broadcast to %d users (roles: admin, doctor, etc.)", notified_count)

        # Email notification (non-blocking attempt)
        _send_email_alert(alert_type, message, risk_score)

        logger.warning("ALERT [%s]: %s (risk=%.2f)", alert_type, message, risk_score)
        return True
    except Exception as exc:
        logger.error("trigger_alert error: %s", exc)
        return False


def _save_alert(doc: dict):
    """Write alert to MongoDB alerts collection."""
    try:
        from app import mongo
        mongo.db.alerts.insert_one(doc)
    except Exception as exc:
        logger.error("_save_alert error: %s", exc)


def _send_email_alert(alert_type: str, message: str, risk_score: float):
    """Send an email alert via SMTP (silently fails if not configured)."""
    try:
        from flask import current_app
        app = current_app._get_current_object()

        if not app.config.get("MAIL_USERNAME"):
            return   # Email not configured — skip silently

        msg = MIMEMultipart("alternative")
        msg["Subject"] = f"[MDR ALERT] {alert_type.upper()} — Risk {risk_score:.0%}"
        msg["From"]    = app.config["MAIL_USERNAME"]
        msg["To"]      = app.config["ALERT_EMAIL_TO"]

        html = f"""
        <h2 style='color:#c0392b'>⚠️ MDR AI System Alert</h2>
        <p><b>Type:</b> {alert_type}</p>
        <p><b>Message:</b> {message}</p>
        <p><b>Risk Score:</b> {risk_score:.2%}</p>
        <p><b>Time:</b> {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}</p>
        """
        msg.attach(MIMEText(html, "html"))

        with smtplib.SMTP(app.config["MAIL_SERVER"], app.config["MAIL_PORT"]) as s:
            s.starttls()
            s.login(app.config["MAIL_USERNAME"], app.config["MAIL_PASSWORD"])
            s.send_message(msg)

        logger.info("Alert email sent for %s", alert_type)
    except Exception as exc:
        logger.debug("Email send skipped: %s", exc)


def get_recent_alerts(limit: int = 50, deduplicate: bool = True) -> list:
    """Return recent alerts from MongoDB, optionally deduplicated."""
    try:
        from app import mongo
        cursor = mongo.db.alerts.find().sort("timestamp", -1).limit(limit)
        alerts = []
        for a in cursor:
            a["_id"] = str(a["_id"])
            if isinstance(a.get("timestamp"), datetime):
                a["timestamp"] = a["timestamp"].isoformat()
            a["duplicate_count"] = 1
            alerts.append(a)

        if not deduplicate:
            return alerts

        grouped = {}
        ordered = []
        for a in alerts:
            ts = (a.get("timestamp") or "")[:16]  # minute bucket
            key = (
                a.get("type", ""),
                (a.get("message") or "").strip().lower(),
                round(float(a.get("risk_score") or 0.0), 2),
                ts,
            )
            if key in grouped:
                grouped[key]["duplicate_count"] += 1
            else:
                grouped[key] = a
                ordered.append(a)

        return ordered
    except Exception as exc:
        logger.error("get_recent_alerts error: %s", exc)
        return []


def update_alert_status(alert_id: str, action: str, actor: str = "") -> bool:
    """Apply workflow action to an alert document."""
    try:
        from app import mongo
        now = datetime.utcnow()
        updates = {"updated_by": actor, "updated_at": now}
        action = (action or "").strip().lower()

        if action == "acknowledge":
            updates.update({"status": "acknowledged", "read": True, "acknowledged_at": now})
        elif action == "dismiss":
            updates.update({"status": "dismissed", "read": True, "dismissed_at": now})
        elif action == "resolve":
            updates.update({"status": "resolved", "read": True, "resolved_at": now})
        elif action == "escalate":
            updates.update({"status": "escalated", "escalated_at": now})
        else:
            return False

        result = mongo.db.alerts.update_one(
            {"_id": ObjectId(alert_id)},
            {"$set": updates},
        )
        return result.modified_count > 0
    except Exception as exc:
        logger.error("update_alert_status error: %s", exc)
        return False
