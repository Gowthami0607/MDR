"""
models/contact_model.py — Contact event document model.
Each document records one close-contact interaction between two tracked persons.
"""

import logging
from datetime import datetime, timedelta
from bson import ObjectId
from app import mongo

logger = logging.getLogger(__name__)


class Contact:
    """Represents a single recorded close-contact event."""

    def __init__(self, doc: dict):
        self._doc = doc

    @property
    def id(self) -> str:
        return str(self._doc["_id"])

    @property
    def risk_score(self) -> float:
        return float(self._doc.get("risk_score", 0.0))

    @property
    def risk_level(self) -> str:
        return self._doc.get("risk_level", "Low")

    # ── CRUD ──────────────────────────────────────────────────────────────────
    @staticmethod
    def create(
        person_a_id: str,
        person_b_id: str,
        person_b_is_mdr: bool,
        duration_seconds: float,
        distance_meters: float,
        mask_status: int,
        zone: str,
        zone_multiplier: float,
        repeated_count: int,
        same_room_duration: float,
        ventilation_score: float,
        risk_score: float,
        risk_level: str,
        shap_reasons: list,
        camera_id: str = "cam_01",
    ) -> "Contact | None":
        """Save a new contact record to MongoDB."""
        try:
            doc = {
                "person_a_id":        person_a_id,
                "person_b_id":        person_b_id,
                "person_b_is_mdr":    person_b_is_mdr,
                "duration_seconds":   round(duration_seconds, 2),
                "distance_meters":    round(distance_meters, 2),
                "mask_status":        mask_status,
                "zone":               zone,
                "zone_multiplier":    zone_multiplier,
                "repeated_count":     repeated_count,
                "same_room_duration": round(same_room_duration, 2),
                "ventilation_score":  ventilation_score,
                "risk_score":         round(risk_score, 4),
                "risk_level":         risk_level,
                "shap_reasons":       shap_reasons,
                "camera_id":          camera_id,
                "timestamp":          datetime.utcnow(),
                "alerted":            False,
            }
            result = mongo.db.contacts.insert_one(doc)
            doc["_id"] = result.inserted_id
            logger.debug("Contact saved: %s ↔ %s risk=%.2f", person_a_id, person_b_id, risk_score)
            return Contact(doc)
        except Exception as exc:
            logger.error("Contact.create error: %s", exc)
            return None

    @staticmethod
    def get_recent(limit: int = 100) -> list:
        """Return the most recent contacts, newest first."""
        try:
            cursor = mongo.db.contacts.find().sort("timestamp", -1).limit(limit)
            return [Contact(d) for d in cursor]
        except Exception as exc:
            logger.error("Contact.get_recent error: %s", exc)
            return []

    @staticmethod
    def get_high_risk(threshold: float = 0.61) -> list:
        """Return contacts with risk_score above threshold."""
        try:
            cursor = mongo.db.contacts.find(
                {"risk_score": {"$gte": threshold}}
            ).sort("timestamp", -1)
            return [Contact(d) for d in cursor]
        except Exception as exc:
            logger.error("Contact.get_high_risk error: %s", exc)
            return []

    @staticmethod
    def count_today() -> int:
        """Count contacts recorded since midnight UTC today."""
        try:
            today = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
            return mongo.db.contacts.count_documents({"timestamp": {"$gte": today}})
        except Exception as exc:
            logger.error("Contact.count_today error: %s", exc)
            return 0

    @staticmethod
    def count_active_persons(hours: int = 24) -> int:
        """Count unique persons seen in recent contact events."""
        try:
            from datetime import timedelta

            start = datetime.utcnow() - timedelta(hours=max(1, int(hours)))
            pipeline = [
                {"$match": {"timestamp": {"$gte": start}}},
                {"$project": {
                    "a": {"$ifNull": ["$person_a_id", "$mdr_patient_id"]},
                    "b": {"$ifNull": ["$person_b_id", "$other_person_track_id"]},
                }},
                {"$project": {"all_persons": ["$a", "$b"]}},
                {"$unwind": "$all_persons"},
                {"$match": {"all_persons": {"$nin": [None, ""]}}},
                {"$group": {"_id": "$all_persons"}},
                {"$count": "total"},
            ]
            result = list(mongo.db.contacts.aggregate(pipeline))
            return int(result[0]["total"]) if result else 0
        except Exception as exc:
            logger.error("Contact.count_active_persons error: %s", exc)
            return 0

    def mark_alerted(self):
        """Flag this contact as having triggered an alert."""
        try:
            mongo.db.contacts.update_one(
                {"_id": self._doc["_id"]}, {"$set": {"alerted": True}}
            )
        except Exception as exc:
            logger.error("mark_alerted error: %s", exc)

    @staticmethod
    def get_filtered(
        start_date: str = "",
        end_date: str = "",
        risk_level: str = "",
        patient: str = "",
        limit: int = 500,
    ) -> list:
        """Filter contacts by date range, risk level, and patient match."""
        try:
            query = {}
            ts = {}

            if start_date:
                ts["$gte"] = datetime.fromisoformat(start_date)
            if end_date:
                ts["$lt"] = datetime.fromisoformat(end_date) + timedelta(days=1)
            if ts:
                query["timestamp"] = ts

            if risk_level:
                query["risk_level"] = risk_level

            if patient:
                needle = {"$regex": patient, "$options": "i"}
                query["$or"] = [
                    {"person_a_id": needle},
                    {"person_b_id": needle},
                    {"person_a_name": needle},
                    {"person_b_name": needle},
                    {"mdr_patient_name": needle},
                    {"contact_name": needle},
                ]

            cursor = mongo.db.contacts.find(query).sort("timestamp", -1).limit(limit)
            return [Contact(d) for d in cursor]
        except Exception as exc:
            logger.error("Contact.get_filtered error: %s", exc)
            return []

    def to_dict(self) -> dict:
        def _clean(value):
            if value is None:
                return ""
            s = str(value).strip()
            return s

        person_a_name = (
            _clean(self._doc.get("person_a_name"))
            or _clean(self._doc.get("mdr_patient_name"))
            or _clean(self._doc.get("patient_name"))
        )
        person_a_id = (
            _clean(self._doc.get("person_a_id"))
            or _clean(self._doc.get("mdr_patient_id"))
            or _clean(self._doc.get("patient_id"))
        )
        person_a = person_a_name or person_a_id

        person_b_name = (
            _clean(self._doc.get("person_b_name"))
            or _clean(self._doc.get("contact_name"))
            or _clean(self._doc.get("other_person_name"))
        )
        person_b_id = (
            _clean(self._doc.get("person_b_id"))
            or _clean(self._doc.get("other_person_track_id"))
            or _clean(self._doc.get("contact_id"))
        )
        person_b = person_b_name or person_b_id

        duration = self._doc.get("duration_seconds")
        if duration is None:
            duration = self._doc.get("contact_duration", 0)
        if duration in (None, ""):
            duration = self._doc.get("contact_duration_seconds", 0)

        distance = self._doc.get("distance_meters")
        if distance in (None, ""):
            normalized = self._doc.get("distance_normalized")
            if normalized not in (None, ""):
                # Historical records stored normalized distance (0-1) on a ~2m scale.
                distance = round(float(normalized) * 2.0, 2)
        if distance in (None, ""):
            distance = 0.0

        risk_score = self._doc.get("risk_score")
        if risk_score in (None, ""):
            risk_score = self._doc.get("risk_probability", 0.0)
        try:
            risk_score = float(risk_score)
        except (TypeError, ValueError):
            risk_score = 0.0

        risk_level = self._doc.get("risk_level")
        if not risk_level:
            if risk_score <= 0.30:
                risk_level = "Low"
            elif risk_score <= 0.60:
                risk_level = "Medium"
            elif risk_score <= 0.80:
                risk_level = "High"
            else:
                risk_level = "Critical"

        shap_reasons = self._doc.get("shap_reasons", [])
        if isinstance(shap_reasons, str):
            shap_reasons = [r.strip() for r in shap_reasons.split(",") if r.strip()]
        if not shap_reasons:
            shap_reasons = self._doc.get("explanations", []) or []

        timestamp = (
            self._doc.get("timestamp")
            or self._doc.get("contact_date")
            or self._doc.get("created_at")
            or ""
        )

        return {
            "id":               self.id,
            "person_a_id":      person_a,
            "person_b_id":      person_b,
            "person_a_name":    person_a_name,
            "person_b_name":    person_b_name,
            "person_b_is_mdr":  self._doc.get("person_b_is_mdr", bool(self._doc.get("patient_id"))),
            "duration_seconds": duration,
            "distance_meters":  distance,
            "risk_score":       risk_score,
            "risk_level":       risk_level,
            "shap_reasons":     shap_reasons,
            "zone":             self._doc.get("zone") or self._doc.get("location", ""),
            "timestamp":        timestamp.isoformat() if hasattr(timestamp, "isoformat") else str(timestamp),
        }
