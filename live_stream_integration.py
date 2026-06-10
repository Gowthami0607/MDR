"""
INTEGRATION GUIDE: Using Enhanced Services with Live Stream
============================================================

This file provides example code for integrating the new enhanced services
into your existing live stream endpoints or batch processing pipelines.
"""

import logging
from flask import Blueprint, jsonify, request
from flask_login import login_required

logger = logging.getLogger(__name__)

# Create a blueprint for live streaming endpoints
live_stream_bp = Blueprint("live_stream_enhanced", __name__)


# ────────────────────────────────────────────────────────────────────
# EXAMPLE 1: Real-Time Live Stream SocketIO Handler
# ────────────────────────────────────────────────────────────────────

def example_socketio_handler(socketio, app):
    """
    Example SocketIO handler for real-time video streaming with face recognition.
    Add this to your app's SocketIO event handlers.
    """

    @socketio.on("stream_frame")
    def handle_stream_frame(data):
        """
        Receive a frame from the client, process it, and emit results.
        
        Expected client data:
        {
            "frame": "<base64 encoded image>",
            "session_id": "unique_session_id",
            "ward": "general_ward",
            "camera_id": "webcam_01"
        }
        """
        try:
            import base64
            import cv2
            import numpy as np
            from services.enhanced_live_stream_service import (
                init_live_session,
                process_live_frame,
                get_session_info,
            )

            # Decode frame
            frame_data = base64.b64decode(data.get("frame", ""))
            frame_array = np.frombuffer(frame_data, dtype=np.uint8)
            frame_bgr = cv2.imdecode(frame_array, cv2.IMREAD_COLOR)

            if frame_bgr is None:
                socketio.emit("error", {"message": "Invalid frame data"})
                return

            session_id = data.get("session_id", request.sid)
            ward = data.get("ward", "general_ward")
            camera_id = data.get("camera_id", "webcam")

            # Initialize session if needed
            if not get_session_info(session_id):
                init_live_session(session_id, ward, camera_id)

            # Process frame
            results = process_live_frame(frame_bgr, session_id)

            # Emit results back to client
            socketio.emit("frame_processed", {
                "frame_index": results.get("frame_index"),
                "detections": results.get("detections"),
                "mdr_detected": results.get("mdr_detected"),
                "active_contacts": results.get("active_contacts"),
                "new_alerts": results.get("new_alerts"),
                "processing_time_ms": results.get("processing_time_ms"),
            })

        except Exception as exc:
            logger.error("stream_frame handler error: %s", exc)
            socketio.emit("error", {"message": str(exc)})


# ────────────────────────────────────────────────────────────────────
# EXAMPLE 2: Batch Video File Processing
# ────────────────────────────────────────────────────────────────────

@live_stream_bp.route("/process-video", methods=["POST"])
@login_required
def process_video_file():
    """
    Process an uploaded video file for MDR detection.
    Uses the new enhanced services for batch processing.
    """
    try:
        import os
        import tempfile
        import cv2
        from werkzeug.utils import secure_filename
        from services.enhanced_live_stream_service import (
            init_live_session,
            process_live_frame,
            cleanup_live_session,
            get_system_performance_stats,
        )

        # Get uploaded file
        if "video" not in request.files:
            return jsonify({"error": "No video file provided"}), 400

        video_file = request.files["video"]
        ward = request.form.get("ward", "general_ward")
        camera_id = request.form.get("camera_id", "file_upload")

        # Save temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            video_file.save(tmp.name)
            temp_video_path = tmp.name

        try:
            # Initialize session
            session_id = f"batch_{int(time.time())}"
            init_live_session(session_id, ward, camera_id)

            # Open video
            cap = cv2.VideoCapture(temp_video_path)
            if not cap.isOpened():
                return jsonify({"error": "Failed to open video"}), 400

            fps = int(cap.get(cv2.CAP_PROP_FPS))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration_seconds = total_frames / fps if fps > 0 else 0

            # Process frames
            frame_index = 0
            detections_summary = {
                "total_frames": 0,
                "mdr_detected": 0,
                "contacts_detected": 0,
                "alerts_generated": 0,
            }

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # Skip frames for faster processing (process every Nth frame)
                frame_skip = max(1, fps // 5)  # Process ~5 frames per second
                if frame_index % frame_skip != 0:
                    frame_index += 1
                    continue

                # Process frame
                results = process_live_frame(frame, session_id, frame_index)

                if not results.get("error"):
                    detections_summary["total_frames"] += 1
                    detections_summary["mdr_detected"] += len(results.get("mdr_detected", []))
                    detections_summary["contacts_detected"] += len(results.get("active_contacts", []))
                    detections_summary["alerts_generated"] += len(results.get("new_alerts", []))

                frame_index += 1

            cap.release()

            # Cleanup session
            final_stats = cleanup_live_session(session_id)

            # Get system performance
            perf_stats = get_system_performance_stats()

            return jsonify({
                "success": True,
                "video_metadata": {
                    "total_frames": total_frames,
                    "fps": fps,
                    "duration_seconds": round(duration_seconds, 2),
                },
                "detections": detections_summary,
                "session_stats": final_stats,
                "system_performance": perf_stats,
            })

        finally:
            # Cleanup temp file
            if os.path.exists(temp_video_path):
                os.remove(temp_video_path)

    except Exception as exc:
        logger.error("process_video_file error: %s", exc)
        return jsonify({"error": str(exc)}), 500


# ────────────────────────────────────────────────────────────────────
# EXAMPLE 3: Patient Photo Download with Face Recognition
# ────────────────────────────────────────────────────────────────────

@live_stream_bp.route("/compare-faces", methods=["POST"])
@login_required
def compare_faces():
    """
    Compare a test image against registered patients.
    Useful for verification and testing face recognition.
    """
    try:
        import cv2
        import numpy as np
        from services.face_service import generate_embedding
        from services.face_recognition_cache import (
            match_embedding_to_patient,
            get_performance_stats,
        )

        if "image" not in request.files:
            return jsonify({"error": "No image provided"}), 400

        image_file = request.files["image"]
        ward_filter = request.form.get("ward", None)

        # Read image
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            image_file.save(tmp.name)
            temp_path = tmp.name

        try:
            # Generate embedding
            embedding = generate_embedding(temp_path)
            if not embedding:
                return jsonify({"error": "No face detected in image"}), 400

            # Match against patients (0.92 threshold for HIGHER accuracy)
            match = match_embedding_to_patient(embedding, threshold=0.92, ward_filter=ward_filter)

            if match:
                return jsonify({
                    "success": True,
                    "match_found": True,
                    "patient": {
                        "patient_id": match["patient_id"],
                        "name": match["name"],
                        "ward": match["ward"],
                        "confidence": match["confidence"],
                    },
                    "cache_stats": get_performance_stats(),
                })
            else:
                return jsonify({
                    "success": True,
                    "match_found": False,
                    "message": "No patient found matching this face",
                    "cache_stats": get_performance_stats(),
                })

        finally:
            import os
            if os.path.exists(temp_path):
                os.remove(temp_path)

    except Exception as exc:
        logger.error("compare_faces error: %s", exc)
        return jsonify({"error": str(exc)}), 500


# ────────────────────────────────────────────────────────────────────
# EXAMPLE 4: Dashboard Statistics Endpoint
# ────────────────────────────────────────────────────────────────────

@live_stream_bp.route("/dashboard/stats", methods=["GET"])
@login_required
def dashboard_stats():
    """
    Get real-time statistics for the dashboard.
    Integrates data from all services.
    """
    try:
        from services.enhanced_live_stream_service import get_system_performance_stats
        from services.face_recognition_cache import get_performance_stats as cache_stats
        from services.photo_service import get_storage_stats
        from services.alert_coordinator import get_alert_statistics
        from app import mongo

        # System performance
        perf = get_system_performance_stats()

        # Cache performance
        cache_info = cache_stats()

        # Storage info
        storage_info = get_storage_stats()

        # Alert statistics
        alert_stats = get_alert_statistics()

        # Patient statistics
        total_patients = mongo.db.patients.count_documents({})
        active_patients = mongo.db.patients.count_documents({"is_active": True})

        # Contact statistics
        today_contacts = mongo.db.contacts.count_documents({
            "timestamp": {"$gte": datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)}
        })

        return jsonify({
            "success": True,
            "timestamp": datetime.utcnow().isoformat(),
            "system": {
                "active_sessions": perf.get("active_sessions", 0),
                "avg_frame_time_ms": perf.get("avg_frame_time_ms", 0),
                "total_frames_processed": perf.get("total_frames", 0),
                "mdr_matches": perf.get("mdr_matches", 0),
                "contacts_detected": perf.get("contacts_detected", 0),
                "alerts_generated": perf.get("alerts_generated", 0),
            },
            "face_recognition": {
                "cached_patients": cache_info.get("cached_patients", 0),
                "cache_hit_rate": cache_info.get("hit_rate", 0),
                "avg_match_time_ms": cache_info.get("avg_match_time_ms", 0),
                "total_matches": cache_info.get("total_matches", 0),
            },
            "storage": {
                "total_patient_photos": storage_info.get("total_patient_photos", 0),
                "total_size_mb": storage_info.get("total_size_mb", 0),
                "avg_photo_size_mb": storage_info.get("avg_size_mb", 0),
            },
            "patients": {
                "total": total_patients,
                "active": active_patients,
                "inactive": total_patients - active_patients,
            },
            "alerts": alert_stats,
            "today_contacts": today_contacts,
        })

    except Exception as exc:
        logger.error("dashboard_stats error: %s", exc)
        return jsonify({"error": str(exc)}), 500


# ────────────────────────────────────────────────────────────────────
# EXAMPLE 5: Manual Cache Refresh (Admin Only)
# ────────────────────────────────────────────────────────────────────

@live_stream_bp.route("/admin/refresh-cache", methods=["POST"])
@login_required
def admin_refresh_cache():
    """
    Manually trigger cache refresh (admin only).
    Useful for testing or after bulk patient import.
    """
    try:
        from flask_login import current_user
        
        # Check admin role
        if not getattr(current_user, "is_admin", False):
            return jsonify({"error": "Admin access required"}), 403

        from services.face_recognition_cache import (
            refresh_embedding_cache,
            get_performance_stats,
        )

        # Force cache refresh
        patient_count = refresh_embedding_cache(force=True)

        # Get updated stats
        stats = get_performance_stats()

        logger.info("Admin user %s triggered cache refresh", current_user.email)

        return jsonify({
            "success": True,
            "message": f"Cache refreshed with {patient_count} patients",
            "stats": stats,
        })

    except Exception as exc:
        logger.error("admin_refresh_cache error: %s", exc)
        return jsonify({"error": str(exc)}), 500


# ────────────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ────────────────────────────────────────────────────────────────────

def import_datetime():
    """Helper to import datetime in examples."""
    from datetime import datetime
    return datetime


# ────────────────────────────────────────────────────────────────────
# USAGE INSTRUCTIONS
# ────────────────────────────────────────────────────────────────────
"""
HOW TO INTEGRATE THESE EXAMPLES INTO YOUR APPLICATION:

1. Add this blueprint to your app factory (app.py):
   
   from routes.live_stream_integration import live_stream_bp
   app.register_blueprint(live_stream_bp, url_prefix="/api/v1/stream")

2. For SocketIO handlers, call the function in your SocketIO setup:
   
   from routes.live_stream_integration import example_socketio_handler
   example_socketio_handler(socketio, app)

3. The endpoints will be available at:
   
   POST /api/v1/stream/process-video       - Batch video processing
   POST /api/v1/stream/compare-faces       - Test face recognition
   GET  /api/v1/stream/dashboard/stats     - Dashboard statistics
   POST /api/v1/stream/admin/refresh-cache - Refresh embedding cache

4. Example JavaScript client for real-time streaming:

   const socket = io();
   
   // Start stream
   socket.emit('stream_frame', {
       frame: base64EncodedFrame,
       session_id: 'session_123',
       ward: 'general_ward',
       camera_id: 'webcam_01'
   });
   
   // Listen for results
   socket.on('frame_processed', (results) => {
       console.log('MDR detected:', results.mdr_detected);
       console.log('Contacts:', results.active_contacts);
       console.log('Alerts:', results.new_alerts);
   });

5. Error handling:

   socket.on('error', (error) => {
       console.error('Stream error:', error.message);
   });
   
   socket.on('stream_ended', (stats) => {
       console.log('Stream finished:', stats);
   });
"""


if __name__ == "__main__":
    # For standalone testing
    print(__doc__)
    print("\nIntegration examples provided above.")
