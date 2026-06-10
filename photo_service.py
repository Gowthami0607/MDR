"""
services/photo_service.py — Enhanced photo management service.
Handles permanent storage, efficient retrieval, caching, and admin operations.
Leverages MongoDB GridFS for binary storage with metadata indexing.
"""

import logging
import mimetypes
import os
from typing import Optional, Tuple, Dict, List
from datetime import datetime, timedelta
from bson import ObjectId

from app import mongo
from gridfs import GridFS
from gridfs.errors import NoFile

logger = logging.getLogger(__name__)

# In-memory cache for frequently accessed photos (LRU pattern)
_photo_cache: Dict[str, dict] = {}
_CACHE_MAX_SIZE = 50
_CACHE_TTL_SECONDS = 3600  # 1 hour


def _gridfs() -> GridFS:
    """Get GridFS instance for binary storage."""
    return GridFS(mongo.db)


def _evict_cache_if_needed():
    """Simple LRU: evict oldest entry if cache is full."""
    if len(_photo_cache) >= _CACHE_MAX_SIZE:
        oldest_key = min(_photo_cache.keys(), 
                        key=lambda k: _photo_cache[k].get("cached_at", 0))
        del _photo_cache[oldest_key]


# ────────────────────────────────────────────────────────────────────
# PUBLIC API: Photo Upload & Management
# ────────────────────────────────────────────────────────────────────

def save_patient_photo(
    file_path: str,
    patient_mongo_id: str,
    patient_id: str,
    original_filename: str,
    is_registration_photo: bool = True,
) -> Optional[str]:
    """
    Permanently store a patient photo in MongoDB GridFS.
    
    Parameters
    ----------
    file_path : absolute path to the image file
    patient_mongo_id : MongoDB ObjectId of patient
    patient_id : human-readable patient ID
    original_filename : original filename (preserved in metadata)
    is_registration_photo : True for registration, False for update
    
    Returns
    -------
    GridFS file_id (string) or None on failure.
    """
    try:
        if not os.path.isfile(file_path):
            logger.error("save_patient_photo: file not found %s", file_path)
            return None

        content_type = mimetypes.guess_type(original_filename)[0] or "image/jpeg"
        metadata = {
            "kind": "patient_photo",
            "patient_mongo_id": str(patient_mongo_id),
            "patient_id": patient_id,
            "original_filename": original_filename,
            "uploaded_at": datetime.utcnow().isoformat(),
            "is_registration_photo": is_registration_photo,
        }

        with open(file_path, "rb") as fh:
            file_id = _gridfs().put(
                fh,
                filename=original_filename,
                content_type=content_type,
                metadata=metadata,
            )

        logger.info("Patient photo stored in GridFS: file_id=%s patient=%s", file_id, patient_id)
        
        # Invalidate cache for this patient to force refresh
        _invalidate_patient_cache(str(patient_mongo_id))
        
        return str(file_id)
    except Exception as exc:
        logger.error("save_patient_photo error: %s", exc)
        return None


def get_photo(file_id: str, use_cache: bool = True) -> Optional[Tuple[bytes, str, str]]:
    """
    Retrieve a photo from GridFS.
    
    Parameters
    ----------
    file_id : GridFS file ID
    use_cache : if True, use in-memory cache for faster retrieval
    
    Returns
    -------
    (binary_data, content_type, filename) or None if not found.
    """
    try:
        # Check cache first
        if use_cache and file_id in _photo_cache:
            cached = _photo_cache[file_id]
            if datetime.utcnow() - cached["cached_at"] < timedelta(seconds=_CACHE_TTL_SECONDS):
                logger.debug("Photo cache hit: %s", file_id)
                return cached["data"], cached["content_type"], cached["filename"]
            else:
                del _photo_cache[file_id]  # Expired

        # Retrieve from GridFS
        oid = ObjectId(file_id)
        grid_out = _gridfs().get(oid)
        data = grid_out.read()
        content_type = grid_out.content_type or "image/jpeg"
        filename = grid_out.filename or "photo.jpg"

        # Cache for future access
        _evict_cache_if_needed()
        _photo_cache[file_id] = {
            "data": (data, content_type, filename),
            "cached_at": datetime.utcnow(),
            "content_type": content_type,
            "filename": filename,
        }

        logger.debug("Photo retrieved and cached: %s", file_id)
        return data, content_type, filename
    except (NoFile, Exception) as exc:
        logger.debug("get_photo error for %s: %s", file_id, exc)
        return None


def delete_photo(file_id: str) -> bool:
    """
    Permanently delete a photo from GridFS.
    Called when a patient is deleted or their photo is replaced.
    """
    try:
        if not file_id:
            return False
        _gridfs().delete(ObjectId(file_id))
        
        # Remove from cache
        _photo_cache.pop(file_id, None)
        
        logger.info("Deleted GridFS photo: %s", file_id)
        return True
    except Exception as exc:
        logger.debug("delete_photo error for %s: %s", file_id, exc)
        return False


def replace_patient_photo(
    patient_mongo_id: str,
    old_file_id: Optional[str],
    new_file_path: str,
    patient_id: str,
    new_filename: str,
) -> Optional[str]:
    """
    Replace a patient's photo: delete old, save new.
    
    Returns
    -------
    New file_id or None on failure.
    """
    try:
        # Delete old photo if exists
        if old_file_id:
            delete_photo(old_file_id)

        # Save new photo
        new_file_id = save_patient_photo(
            new_file_path,
            patient_mongo_id,
            patient_id,
            new_filename,
            is_registration_photo=False,
        )
        return new_file_id
    except Exception as exc:
        logger.error("replace_patient_photo error: %s", exc)
        return None


def get_patient_photo_file_id(patient_mongo_id: str) -> Optional[str]:
    """
    Get the current photo file_id for a patient from database.
    """
    try:
        from bson import ObjectId
        doc = mongo.db.patients.find_one({"_id": ObjectId(patient_mongo_id)})
        return doc.get("photo_file_id") if doc else None
    except Exception as exc:
        logger.error("get_patient_photo_file_id error: %s", exc)
        return None


def update_patient_photo_reference(
    patient_mongo_id: str,
    new_file_id: str,
    new_filename: str,
) -> bool:
    """
    Update the patient document with new photo reference.
    """
    try:
        from bson import ObjectId
        result = mongo.db.patients.update_one(
            {"_id": ObjectId(patient_mongo_id)},
            {
                "$set": {
                    "photo_file_id": new_file_id,
                    "photo_filename": new_filename,
                    "photo_updated_at": datetime.utcnow(),
                }
            },
        )
        return result.modified_count > 0
    except Exception as exc:
        logger.error("update_patient_photo_reference error: %s", exc)
        return False


# ────────────────────────────────────────────────────────────────────
# BATCH RETRIEVAL: For efficient face recognition loops
# ────────────────────────────────────────────────────────────────────

def get_patient_photos_batch(patient_mongo_ids: List[str]) -> Dict[str, Optional[Tuple[bytes, str, str]]]:
    """
    Efficiently retrieve photos for multiple patients in one batch.
    Returns dict mapping patient_mongo_id -> (data, content_type, filename) or None.
    """
    try:
        result = {}
        for pid in patient_mongo_ids:
            doc = mongo.db.patients.find_one({"_id": ObjectId(pid)})
            if doc and doc.get("photo_file_id"):
                photo = get_photo(doc["photo_file_id"], use_cache=True)
                result[pid] = photo
            else:
                result[pid] = None
        return result
    except Exception as exc:
        logger.error("get_patient_photos_batch error: %s", exc)
        return {pid: None for pid in patient_mongo_ids}


def get_all_patient_photos() -> Dict[str, Optional[Tuple[bytes, str, str]]]:
    """
    Get photos for all active patients.
    Useful for periodic cache warming.
    """
    try:
        result = {}
        active_patients = mongo.db.patients.find({"is_active": True}, {"_id": 1, "photo_file_id": 1})
        patient_ids = [str(p["_id"]) for p in active_patients]
        return get_patient_photos_batch(patient_ids)
    except Exception as exc:
        logger.error("get_all_patient_photos error: %s", exc)
        return {}


# ────────────────────────────────────────────────────────────────────
# CACHE MANAGEMENT
# ────────────────────────────────────────────────────────────────────

def _invalidate_patient_cache(patient_mongo_id: str):
    """Clear cached photos for a specific patient."""
    try:
        doc = mongo.db.patients.find_one({"_id": ObjectId(patient_mongo_id)})
        if doc and doc.get("photo_file_id"):
            _photo_cache.pop(str(doc["photo_file_id"]), None)
        logger.debug("Invalidated cache for patient: %s", patient_mongo_id)
    except Exception as exc:
        logger.debug("_invalidate_patient_cache error: %s", exc)


def clear_photo_cache():
    """Clear entire in-memory photo cache."""
    global _photo_cache
    _photo_cache.clear()
    logger.info("Cleared photo cache")


def get_cache_stats() -> dict:
    """Return cache performance statistics."""
    return {
        "cached_photos": len(_photo_cache),
        "cache_max_size": _CACHE_MAX_SIZE,
        "cache_ttl_seconds": _CACHE_TTL_SECONDS,
    }


# ────────────────────────────────────────────────────────────────────
# CLEANUP & MAINTENANCE
# ────────────────────────────────────────────────────────────────────

def cleanup_orphaned_photos() -> int:
    """
    Find and delete GridFS photos not referenced by any patient.
    Returns count of deleted files.
    """
    try:
        # Get all photo file IDs from patients
        valid_ids = set()
        for doc in mongo.db["patients"].find({}, {"photo_file_id": 1}):
            if doc.get("photo_file_id"):
                valid_ids.add(ObjectId(doc["photo_file_id"]))

        # Use GridFS to list all files with patient_photo metadata
        import gridfs
        gfs = gridfs.GridFS(mongo.db)
        files_collection = mongo.db["fs.files"]
        deleted_count = 0
        for grid_file in files_collection.find({"metadata.kind": "patient_photo"}):
            if grid_file["_id"] not in valid_ids:
                gfs.delete(grid_file["_id"])
                deleted_count += 1
                logger.info("Deleted orphaned photo: %s", grid_file["_id"])

        return deleted_count
    except Exception as exc:
        logger.error("cleanup_orphaned_photos error: %s", exc)
        return 0


def get_storage_stats() -> dict:
    """Return GridFS storage statistics."""
    try:
        total_size = 0
        file_count = 0
        files_collection = mongo.db["fs.files"]
        for grid_file in files_collection.find({"metadata.kind": "patient_photo"}):
            file_count += 1
            total_size += grid_file.get("length", 0)

        return {
            "total_patient_photos": file_count,
            "total_size_mb": round(total_size / (1024 * 1024), 2),
            "avg_size_mb": round((total_size / file_count / (1024 * 1024)), 2) if file_count > 0 else 0,
        }
    except Exception as exc:
        logger.error("get_storage_stats error: %s", exc)
        return {"total_patient_photos": 0, "total_size_mb": 0, "avg_size_mb": 0}
