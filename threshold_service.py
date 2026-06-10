"""
services/threshold_service.py — configurable contact/risk thresholds.
Supports global, ward-level, and patient-level overrides.
"""

import logging
from datetime import datetime

from app import mongo
from config import get_config

logger = logging.getLogger(__name__)


def _defaults() -> dict:
    cfg = get_config()
    return {
        "distance_meters": float(getattr(cfg, "CONTACT_DISTANCE_THRESHOLD", 2.0)),
        "duration_seconds": float(getattr(cfg, "CONTACT_DURATION_THRESHOLD", 30)),
        "high_risk_score": 0.61,
    }


def get_effective_thresholds(ward: str = "", patient_id: str = "") -> dict:
    """Resolve thresholds by precedence: global < ward < patient."""
    thresholds = _defaults()
    try:
        global_doc = mongo.db.thresholds.find_one({"scope": "global"})
        if global_doc:
            thresholds.update({
                "distance_meters": float(global_doc.get("distance_meters", thresholds["distance_meters"])),
                "duration_seconds": float(global_doc.get("duration_seconds", thresholds["duration_seconds"])),
                "high_risk_score": float(global_doc.get("high_risk_score", thresholds["high_risk_score"])),
            })

        if ward:
            ward_doc = mongo.db.thresholds.find_one({"scope": "ward", "ward": ward})
            if ward_doc:
                thresholds.update({
                    "distance_meters": float(ward_doc.get("distance_meters", thresholds["distance_meters"])),
                    "duration_seconds": float(ward_doc.get("duration_seconds", thresholds["duration_seconds"])),
                    "high_risk_score": float(ward_doc.get("high_risk_score", thresholds["high_risk_score"])),
                })

        if patient_id:
            p_doc = mongo.db.thresholds.find_one({"scope": "patient", "patient_id": patient_id})
            if p_doc:
                thresholds.update({
                    "distance_meters": float(p_doc.get("distance_meters", thresholds["distance_meters"])),
                    "duration_seconds": float(p_doc.get("duration_seconds", thresholds["duration_seconds"])),
                    "high_risk_score": float(p_doc.get("high_risk_score", thresholds["high_risk_score"])),
                })
    except Exception as exc:
        logger.error("get_effective_thresholds error: %s", exc)
    return thresholds


def upsert_threshold(scope: str, distance_meters: float, duration_seconds: float,
                     high_risk_score: float, ward: str = "", patient_id: str = "",
                     updated_by: str = "") -> bool:
    """Create or update a threshold profile."""
    try:
        doc = {
            "scope": scope,
            "distance_meters": float(distance_meters),
            "duration_seconds": float(duration_seconds),
            "high_risk_score": float(high_risk_score),
            "updated_by": updated_by,
            "updated_at": datetime.utcnow(),
        }
        key = {"scope": scope}
        if scope == "ward":
            doc["ward"] = ward
            key["ward"] = ward
        if scope == "patient":
            doc["patient_id"] = patient_id
            key["patient_id"] = patient_id
        mongo.db.thresholds.update_one(key, {"$set": doc}, upsert=True)
        return True
    except Exception as exc:
        logger.error("upsert_threshold error: %s", exc)
        return False

