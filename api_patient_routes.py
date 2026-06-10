"""
routes/api_patient_routes.py — REST API endpoints for patient management.
Supports CRUD operations, photo upload/download, and face embedding management.
Admin-only access with comprehensive validation and error handling.
"""

import logging
import os
import mimetypes
from werkzeug.utils import secure_filename

from flask import Blueprint, current_app, jsonify, request
from flask_login import current_user, login_required
from bson import ObjectId

from models.patient_model import Patient
from utils.decorators import admin_required

logger = logging.getLogger(__name__)

api_patient_bp = Blueprint("api_patient", __name__)

# Allowed file extensions for photos
ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png', 'gif', 'webp'}
MAX_PHOTO_SIZE_MB = 5


def _allowed_file(filename: str) -> bool:
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def _get_file_size_mb(file_path: str) -> float:
    """Get file size in MB."""
    return os.path.getsize(file_path) / (1024 * 1024)


# ────────────────────────────────────────────────────────────────────
# GET ENDPOINTS
# ────────────────────────────────────────────────────────────────────

@api_patient_bp.route("/patients", methods=["GET"])
@login_required
@admin_required
def list_patients():
    """
    List all patients with metadata (include_inactive flag optional).
    Query params:
    - include_inactive: true/false
    - ward: filter by ward
    - limit: max results (default 100)
    """
    try:
        include_inactive = request.args.get("include_inactive", "false").lower() == "true"
        ward_filter = request.args.get("ward", "").strip()
        limit = min(int(request.args.get("limit", 100)), 500)

        patients = Patient.get_all(include_inactive=include_inactive)

        # Filter by ward if specified
        if ward_filter:
            patients = [p for p in patients if p.ward == ward_filter]

        # Limit results
        patients = patients[:limit]

        return jsonify({
            "success": True,
            "count": len(patients),
            "patients": [p.to_dict() for p in patients],
        })
    except Exception as exc:
        logger.error("list_patients error: %s", exc)
        return jsonify({"success": False, "error": str(exc)}), 500


@api_patient_bp.route("/patients/<patient_id>", methods=["GET"])
@login_required
@admin_required
def get_patient(patient_id):
    """Get detailed patient information."""
    try:
        patient = Patient.get_by_id(patient_id)
        if not patient:
            return jsonify({"success": False, "error": "Patient not found"}), 404

        return jsonify({
            "success": True,
            "patient": patient.to_dict(),
            "embeddings_count": len(patient.embeddings),
            "has_photo": patient.has_photo,
        })
    except Exception as exc:
        logger.error("get_patient error: %s", exc)
        return jsonify({"success": False, "error": str(exc)}), 500


@api_patient_bp.route("/patients/<patient_id>/photo", methods=["GET"])
@login_required
def get_patient_photo(patient_id):
    """
    Download patient's registration photo.
    Accessible to logged-in users (not restricted to admin).
    """
    try:
        patient = Patient.get_by_id(patient_id)
        if not patient or not patient.has_photo:
            return jsonify({"error": "Photo not found"}), 404

        photo_data, content_type, filename = patient.get_photo_data()
        if not photo_data:
            return jsonify({"error": "Photo retrieval failed"}), 500

        return current_app.response_class(
            response=photo_data,
            status=200,
            mimetype=content_type,
            headers={"Content-Disposition": f"inline; filename={filename}"}
        )
    except Exception as exc:
        logger.error("get_patient_photo error: %s", exc)
        return jsonify({"error": str(exc)}), 500


# ────────────────────────────────────────────────────────────────────
# CREATE ENDPOINTS
# ────────────────────────────────────────────────────────────────────

@api_patient_bp.route("/patients", methods=["POST"])
@login_required
@admin_required
def register_patient():
    """
    Register a new MDR patient with optional photo.
    Multipart form data:
    - name (required)
    - patient_id (required)
    - ward (required)
    - mdr_type (required)
    - embeddings (JSON string, optional - for initial embeddings)
    - photo (file, optional)
    """
    try:
        from services.face_service import generate_embedding
        from services.photo_service import save_patient_photo

        # Validate required fields
        name = request.form.get("name", "").strip()
        patient_id = request.form.get("patient_id", "").strip()
        ward = request.form.get("ward", "").strip()
        mdr_type = request.form.get("mdr_type", "").strip()

        if not all([name, patient_id, ward, mdr_type]):
            return jsonify({
                "success": False,
                "error": "Missing required fields: name, patient_id, ward, mdr_type"
            }), 400

        # Handle photo if provided
        photo_file_id = ""
        photo_filename = ""
        embeddings = []

        if "photo" in request.files:
            photo = request.files["photo"]
            if photo.filename and _allowed_file(photo.filename):
                # Save temp file
                temp_path = os.path.join(
                    current_app.config["UPLOAD_FOLDER"],
                    secure_filename(f"temp_{photo.filename}")
                )
                photo.save(temp_path)

                # Check file size
                if _get_file_size_mb(temp_path) > MAX_PHOTO_SIZE_MB:
                    os.remove(temp_path)
                    return jsonify({
                        "success": False,
                        "error": f"Photo size exceeds {MAX_PHOTO_SIZE_MB}MB limit"
                    }), 400

                # Create patient first to get ID
                temp_patient = Patient.create(
                    name=name,
                    patient_id=patient_id,
                    ward=ward,
                    mdr_type=mdr_type,
                    embeddings=[],
                    registered_by=current_user.email,
                )

                if not temp_patient:
                    os.remove(temp_path)
                    return jsonify({
                        "success": False,
                        "error": "Failed to create patient"
                    }), 500

                # Generate embedding from photo
                embedding = generate_embedding(temp_path)
                if embedding:
                    embeddings = [embedding]

                # Save photo to GridFS
                photo_file_id = save_patient_photo(
                    temp_path,
                    temp_patient.id,
                    patient_id,
                    photo.filename,
                    is_registration_photo=True
                )

                photo_filename = photo.filename if photo_file_id else ""

                # Update patient with photo reference
                if photo_file_id:
                    temp_patient.update_photo(photo_file_id, photo_filename)

                # ── FIX: Save generated embedding to patient record ──────
                if embeddings:
                    from app import mongo
                    mongo.db.patients.update_one(
                        {"_id": ObjectId(temp_patient.id)},
                        {"$set": {"embeddings": embeddings}},
                    )
                    logger.info(
                        "Saved %d embedding(s) for patient %s",
                        len(embeddings), patient_id,
                    )

                # Clean up temp file
                os.remove(temp_path)

                logger.info("Patient registered with photo: %s", patient_id)
                return jsonify({
                    "success": True,
                    "patient_id": temp_patient.id,
                    "message": "Patient registered with photo",
                    "embedding_generated": bool(embedding),
                    "photo_stored": bool(photo_file_id),
                }), 201

        # Register without photo
        patient = Patient.create(
            name=name,
            patient_id=patient_id,
            ward=ward,
            mdr_type=mdr_type,
            embeddings=embeddings,
            registered_by=current_user.email,
        )

        if not patient:
            return jsonify({
                "success": False,
                "error": "Failed to create patient"
            }), 500

        logger.info("Patient registered: %s", patient_id)
        return jsonify({
            "success": True,
            "patient_id": patient.id,
            "message": "Patient registered successfully"
        }), 201

    except Exception as exc:
        logger.error("register_patient error: %s", exc)
        return jsonify({"success": False, "error": str(exc)}), 500


# ────────────────────────────────────────────────────────────────────
# UPDATE ENDPOINTS
# ────────────────────────────────────────────────────────────────────

@api_patient_bp.route("/patients/<patient_id>", methods=["PUT"])
@login_required
@admin_required
def update_patient(patient_id):
    """
    Update patient information.
    Supports: name, ward, mdr_type
    """
    try:
        patient = Patient.get_by_id(patient_id)
        if not patient:
            return jsonify({"success": False, "error": "Patient not found"}), 404

        data = request.get_json()
        updated_fields = {}

        # Update allowed fields
        if "name" in data and data["name"]:
            updated_fields["name"] = data["name"].strip()
        if "ward" in data and data["ward"]:
            updated_fields["ward"] = data["ward"].strip()
        if "mdr_type" in data and data["mdr_type"]:
            updated_fields["mdr_type"] = data["mdr_type"].strip()

        if not updated_fields:
            return jsonify({
                "success": False,
                "error": "No valid fields to update"
            }), 400

        if patient.update_info(**updated_fields):
            logger.info("Patient updated: %s", patient_id)
            return jsonify({
                "success": True,
                "message": "Patient updated successfully",
                "patient": patient.to_dict(),
            })
        else:
            return jsonify({
                "success": False,
                "error": "Update failed"
            }), 500

    except Exception as exc:
        logger.error("update_patient error: %s", exc)
        return jsonify({"success": False, "error": str(exc)}), 500


@api_patient_bp.route("/patients/<patient_id>/photo", methods=["POST"])
@login_required
@admin_required
def upload_patient_photo(patient_id):
    """
    Upload or replace a patient's photo.
    Form data:
    - photo (required): image file
    """
    try:
        from services.face_service import generate_embedding
        from services.photo_service import replace_patient_photo

        patient = Patient.get_by_id(patient_id)
        if not patient:
            return jsonify({"success": False, "error": "Patient not found"}), 404

        if "photo" not in request.files:
            return jsonify({
                "success": False,
                "error": "No photo file provided"
            }), 400

        photo = request.files["photo"]
        if not photo.filename or not _allowed_file(photo.filename):
            return jsonify({
                "success": False,
                "error": f"Invalid file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
            }), 400

        # Save temp file
        temp_path = os.path.join(
            current_app.config["UPLOAD_FOLDER"],
            secure_filename(f"temp_{photo.filename}")
        )
        photo.save(temp_path)

        try:
            # Check file size
            if _get_file_size_mb(temp_path) > MAX_PHOTO_SIZE_MB:
                os.remove(temp_path)
                return jsonify({
                    "success": False,
                    "error": f"Photo size exceeds {MAX_PHOTO_SIZE_MB}MB limit"
                }), 400

            # Generate new embedding
            embedding = generate_embedding(temp_path)

            # ── FIX: Save new embedding to patient record ─────────────
            if embedding:
                from app import mongo
                mongo.db.patients.update_one(
                    {"_id": ObjectId(patient_id)},
                    {"$set": {"embeddings": [embedding]}},
                )
                logger.info(
                    "Updated embedding for patient %s from new photo",
                    patient_id,
                )

            # Replace photo in GridFS
            new_file_id = replace_patient_photo(
                patient.id,
                patient.photo_file_id,
                temp_path,
                patient.patient_id,
                photo.filename,
            )

            if not new_file_id:
                return jsonify({
                    "success": False,
                    "error": "Failed to save photo"
                }), 500

            logger.info("Patient photo updated: %s", patient_id)
            return jsonify({
                "success": True,
                "message": "Photo uploaded successfully",
                "photo_file_id": new_file_id,
                "photo_filename": photo.filename,
                "embedding_generated": bool(embedding),
            })

        finally:
            # Clean up temp file
            if os.path.exists(temp_path):
                os.remove(temp_path)

    except Exception as exc:
        logger.error("upload_patient_photo error: %s", exc)
        return jsonify({"success": False, "error": str(exc)}), 500


# ────────────────────────────────────────────────────────────────────
# DELETE ENDPOINTS
# ────────────────────────────────────────────────────────────────────

@api_patient_bp.route("/patients/<patient_id>", methods=["DELETE"])
@login_required
@admin_required
def delete_patient(patient_id):
    """
    Permanently delete a patient and associated photo.
    This is a hard delete - cannot be undone.
    """
    try:
        patient = Patient.get_by_id(patient_id)
        if not patient:
            return jsonify({"success": False, "error": "Patient not found"}), 404

        # Confirm deletion (should ideally require confirmation from client)
        if Patient.hard_delete(patient_id):
            logger.warning("Patient permanently deleted by %s: %s", current_user.email, patient_id)
            return jsonify({
                "success": True,
                "message": "Patient permanently deleted"
            })
        else:
            return jsonify({
                "success": False,
                "error": "Deletion failed"
            }), 500

    except Exception as exc:
        logger.error("delete_patient error: %s", exc)
        return jsonify({"success": False, "error": str(exc)}), 500


# ────────────────────────────────────────────────────────────────────
# STATISTICS & MONITORING
# ────────────────────────────────────────────────────────────────────

@api_patient_bp.route("/patients/stats/summary", methods=["GET"])
@login_required
@admin_required
def patient_stats():
    """Get patient database statistics."""
    try:
        from app import mongo
        from services.photo_service import get_storage_stats

        total_patients = mongo.db.patients.count_documents({})
        active_patients = mongo.db.patients.count_documents({"is_active": True})
        patients_with_photos = mongo.db.patients.count_documents({"photo_file_id": {"$exists": True, "$ne": None}})

        storage_stats = get_storage_stats()

        return jsonify({
            "success": True,
            "statistics": {
                "total_patients": total_patients,
                "active_patients": active_patients,
                "patients_with_photos": patients_with_photos,
                "photo_coverage": round(100 * patients_with_photos / total_patients, 1) if total_patients > 0 else 0,
                **storage_stats,
            }
        })
    except Exception as exc:
        logger.error("patient_stats error: %s", exc)
        return jsonify({"success": False, "error": str(exc)}), 500


@api_patient_bp.route("/cache/refresh", methods=["POST"])
@login_required
@admin_required
def refresh_embedding_cache():
    """
    Manually trigger embedding cache refresh for face recognition.
    """
    try:
        from services.face_recognition_cache import refresh_embedding_cache, get_performance_stats

        count = refresh_embedding_cache(force=True)
        stats = get_performance_stats()

        return jsonify({
            "success": True,
            "message": f"Embedding cache refreshed with {count} patients",
            "performance": stats,
        })
    except Exception as exc:
        logger.error("refresh_embedding_cache error: %s", exc)
        return jsonify({"success": False, "error": str(exc)}), 500
