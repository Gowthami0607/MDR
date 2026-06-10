"""
models/patient_model.py — MDR Patient document model.
Stores patient metadata, face embeddings, and photo reference (GridFS in MongoDB).
"""

import logging
from datetime import datetime
from bson import ObjectId
from app import mongo

logger = logging.getLogger(__name__)


class Patient:
    """
    Represents a registered MDR patient.
    Face embeddings are stored as lists of floats; registration photos are stored in MongoDB GridFS.
    """

    def __init__(self, doc: dict):
        self._doc = doc

    @property
    def id(self) -> str:
        return str(self._doc["_id"])

    @property
    def name(self) -> str:
        return self._doc.get("name", "Unknown")

    @property
    def patient_id(self) -> str:
        return self._doc.get("patient_id", "")

    @property
    def ward(self) -> str:
        return self._doc.get("ward", "")

    @property
    def mdr_type(self) -> str:
        return self._doc.get("mdr_type", "")

    @property
    def embeddings(self) -> list:
        """Face embedding vectors (list of 512-dim floats)."""
        return self._doc.get("embeddings", [])

    @property
    def is_active(self) -> bool:
        return self._doc.get("is_active", True)

    @property
    def photo_file_id(self) -> str:
        """GridFS file ID for patient registration photo."""
        return self._doc.get("photo_file_id", "")

    @property
    def photo_filename(self) -> str:
        """Original filename of the photo."""
        return self._doc.get("photo_filename", "")

    @property
    def photo_updated_at(self) -> datetime:
        """Timestamp when photo was last updated."""
        return self._doc.get("photo_updated_at", self._doc.get("registered_at"))

    @property
    def has_photo(self) -> bool:
        """Check if patient has a registered photo."""
        return bool(self._doc.get("photo_file_id"))

    def get_photo_data(self) -> tuple:
        """
        Retrieve photo binary data and metadata.
        Returns (photo_bytes, content_type, filename) or (None, None, None).
        """
        if not self.has_photo:
            return None, None, None
        try:
            from services.photo_service import get_photo
            return get_photo(self.photo_file_id, use_cache=True) or (None, None, None)
        except Exception as exc:
            logger.warning("Failed to retrieve photo for %s: %s", self.id, exc)
            return None, None, None

    # ── CRUD ──────────────────────────────────────────────────────────────────
    @staticmethod
    def create(
        name: str,
        patient_id: str,
        ward: str,
        mdr_type: str,
        embeddings: list,
        registered_by: str,
        photo_file_id: str = "",
        photo_filename: str = "",
    ) -> "Patient | None":
        """Insert a new MDR patient with face embeddings and optional GridFS photo."""
        try:
            doc = {
                "name": name.strip(),
                "patient_id": patient_id.strip(),
                "ward": ward.strip(),
                "mdr_type": mdr_type.strip(),
                "embeddings": embeddings,   # list of 512-float vectors
                "photo_file_id": photo_file_id or None,
                "photo_filename": photo_filename or None,
                "registered_by": registered_by,
                "registered_at": datetime.utcnow(),
                "is_active": True,
                "detection_count": 0,
                "last_detected": None,
                "storage": "mongodb",
            }
            result = mongo.db.patients.insert_one(doc)
            doc["_id"] = result.inserted_id

            # Permanent disk backup (survives Mongo restarts / populate_data clears)
            try:
                from services.patient_store_service import upsert_patient_backup
                upsert_patient_backup(doc)
            except Exception as backup_exc:
                logger.warning("Patient disk backup failed: %s", backup_exc)

            logger.info("MDR patient registered: %s (%s)", name, patient_id)
            return Patient(doc)
        except Exception as exc:
            logger.error("Patient.create error: %s", exc)
            return None

    @staticmethod
    def get_all_active() -> list:
        """Return all active patients (for face matching loop)."""
        try:
            return [Patient(d) for d in mongo.db.patients.find({"is_active": True})]
        except Exception as exc:
            logger.error("Patient.get_all_active error: %s", exc)
            return []

    @staticmethod
    def get_all(include_inactive: bool = False) -> list:
        """Return patients; by default only active."""
        try:
            query = {} if include_inactive else {"is_active": True}
            return [Patient(d) for d in mongo.db.patients.find(query)]
        except Exception as exc:
            logger.error("Patient.get_all error: %s", exc)
            return []

    @staticmethod
    def hard_delete(patient_mongo_id: str) -> bool:
        """Permanently delete patient from MongoDB and disk backup."""
        try:
            doc = mongo.db.patients.find_one({"_id": ObjectId(patient_mongo_id)})
            if not doc:
                return False
            mongo.db.patients.delete_one({"_id": doc["_id"]})
            try:
                from services.mongo_storage_service import delete_photo
                if doc.get("photo_file_id"):
                    delete_photo(str(doc["photo_file_id"]))
            except Exception:
                pass
            try:
                from services.patient_store_service import remove_patient_backup
                remove_patient_backup(
                    patient_id=str(doc.get("patient_id", "")),
                    mongo_id=str(doc["_id"]),
                )
            except Exception:
                pass
            logger.info("Patient permanently deleted: %s", doc.get("name", ""))
            return True
        except Exception as exc:
            logger.error("Patient.hard_delete error: %s", exc)
            return False

    @staticmethod
    def get_by_id(patient_mongo_id: str) -> "Patient | None":
        try:
            doc = mongo.db.patients.find_one({"_id": ObjectId(patient_mongo_id)})
            return Patient(doc) if doc else None
        except Exception as exc:
            logger.error("Patient.get_by_id error: %s", exc)
            return None

    def increment_detection(self):
        """Bump the detection counter and update last_detected timestamp."""
        try:
            mongo.db.patients.update_one(
                {"_id": self._doc["_id"]},
                {"$inc": {"detection_count": 1},
                 "$set": {"last_detected": datetime.utcnow()}},
            )
        except Exception as exc:
            logger.error("increment_detection error: %s", exc)

    def update_photo(self, new_file_id: str, new_filename: str) -> bool:
        """Update patient's photo reference (called after uploading new photo)."""
        try:
            from services.photo_service import update_patient_photo_reference
            success = update_patient_photo_reference(self.id, new_file_id, new_filename)
            if success:
                self._doc["photo_file_id"] = new_file_id
                self._doc["photo_filename"] = new_filename
                self._doc["photo_updated_at"] = datetime.utcnow()
                logger.info("Patient photo updated: %s", self.id)
            return success
        except Exception as exc:
            logger.error("update_photo error: %s", exc)
            return False

    def update_info(self, **kwargs) -> bool:
        """
        Update patient information fields (name, ward, mdr_type, etc).
        Called by admin when modifying patient details.
        """
        try:
            allowed_fields = {"name", "ward", "mdr_type"}
            updates = {k: v for k, v in kwargs.items() if k in allowed_fields and v is not None}
            
            if not updates:
                return False

            updates["updated_at"] = datetime.utcnow()
            result = mongo.db.patients.update_one(
                {"_id": self._doc["_id"]},
                {"$set": updates},
            )

            if result.modified_count > 0:
                self._doc.update(updates)
                logger.info("Patient info updated: %s", self.id)
                return True
            return False
        except Exception as exc:
            logger.error("update_info error: %s", exc)
            return False

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "patient_id": self.patient_id,
            "ward": self.ward,
            "mdr_type": self.mdr_type,
            "is_active": self.is_active,
            "detection_count": self._doc.get("detection_count", 0),
            "last_detected": self._doc.get("last_detected", ""),
            "has_photo": self.has_photo,
            "photo_filename": self.photo_filename,
            "photo_updated_at": self.photo_updated_at.isoformat() if self.photo_updated_at else None,
            "registered_at": self._doc.get("registered_at", "").isoformat() if isinstance(self._doc.get("registered_at"), datetime) else self._doc.get("registered_at", ""),
        }
