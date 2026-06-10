"""
INITIALIZATION SCRIPT: MDR System Enhancement
==============================================

This script demonstrates how to initialize and integrate all new services
into the existing MDR system on application startup.

Add this to your app factory or initialization process.
"""

import logging

logger = logging.getLogger(__name__)


def initialize_mdr_enhancements():
    """
    Initialize all enhanced MDR services on application startup.
    Call this in create_app() after initializing Flask extensions.
    """
    try:
        # ── STEP 1: Initialize Embedding Cache ─────────────────────────────
        logger.info("Initializing face recognition embedding cache...")
        try:
            from services.face_recognition_cache import initialize_cache
            success = initialize_cache()
            if success:
                logger.info("✓ Embedding cache initialized successfully")
            else:
                logger.warning("⚠ Embedding cache initialization returned False")
        except Exception as exc:
            logger.error("Embedding cache initialization failed: %s", exc)

        # ── STEP 2: Cleanup Old Alert Cooldowns ────────────────────────────
        logger.info("Cleaning up stale alert cooldowns...")
        try:
            from services.alert_coordinator import cleanup_stale_cooldowns
            count = cleanup_stale_cooldowns(older_than_minutes=120)
            logger.info("✓ Cleaned up %d stale cooldown entries", count)
        except Exception as exc:
            logger.warning("Alert cooldown cleanup skipped: %s", exc)

        # ── STEP 3: Cleanup Orphaned Photos ────────────────────────────────
        logger.info("Cleaning up orphaned photos in storage...")
        try:
            from services.photo_service import cleanup_orphaned_photos, get_storage_stats
            deleted_count = cleanup_orphaned_photos()
            stats = get_storage_stats()
            logger.info(
                "✓ Deleted %d orphaned photos | Storage: %d photos, %.1f MB",
                deleted_count,
                stats["total_patient_photos"],
                stats["total_size_mb"],
            )
        except Exception as exc:
            logger.warning("Photo cleanup skipped: %s", exc)

        # ── STEP 4: Verify Database Indexes ────────────────────────────────
        logger.info("Verifying database indexes...")
        try:
            from app import mongo
            # Just verify connection, indexes created in app.py
            indexes = mongo.db.patients.index_information()
            logger.info("✓ Database indexes verified: %d indexes on patients collection", len(indexes))
        except Exception as exc:
            logger.warning("Database index verification skipped: %s", exc)

        # ── STEP 5: Log System Configuration ───────────────────────────────
        logger.info("━" * 70)
        logger.info("MDR SYSTEM ENHANCEMENTS INITIALIZED")
        logger.info("━" * 70)
        try:
            from services.face_recognition_cache import get_performance_stats as cache_stats
            from services.photo_service import get_storage_stats as photo_stats
            
            cache_info = cache_stats()
            photo_info = photo_stats()
            
            logger.info(
                "Face Recognition: %d patients cached | Hit rate: %.1f%%",
                cache_info.get("cached_patients", 0),
                cache_info.get("hit_rate", 0),
            )
            logger.info(
                "Photo Storage: %d photos | %.1f MB total",
                photo_info.get("total_patient_photos", 0),
                photo_info.get("total_size_mb", 0),
            )
        except Exception as exc:
            logger.debug("Stats retrieval skipped: %s", exc)

        logger.info("✓ All MDR system enhancements ready")
        return True

    except Exception as exc:
        logger.error("MDR enhancement initialization failed: %s", exc)
        return False


def register_socketio_handlers(socketio):
    """
    Register SocketIO event handlers for real-time streaming.
    Call this after setting up socketio in create_app().
    """
    try:
        logger.info("Registering SocketIO event handlers...")

        @socketio.on("connect")
        def handle_connect():
            logger.debug("Client connected: %s", request.sid)
            socketio.emit("response", {"data": "Connected to MDR system"})

        @socketio.on("disconnect")
        def handle_disconnect():
            from services.enhanced_live_stream_service import cleanup_live_session
            session_id = request.sid
            logger.debug("Client disconnected: %s", session_id)
            cleanup_live_session(session_id)

        @socketio.on("start_stream")
        def handle_start_stream(data):
            from services.enhanced_live_stream_service import init_live_session
            session_id = request.sid
            ward = data.get("ward", "general_ward")
            camera_id = data.get("camera_id", "webcam")
            
            session = init_live_session(session_id, ward, camera_id)
            if session:
                socketio.emit("stream_started", {"session_id": session_id})
            else:
                socketio.emit("error", {"message": "Failed to start stream"})

        @socketio.on("end_stream")
        def handle_end_stream():
            from services.enhanced_live_stream_service import cleanup_live_session
            session_id = request.sid
            stats = cleanup_live_session(session_id)
            socketio.emit("stream_ended", stats)

        logger.info("✓ SocketIO handlers registered")
        return True

    except Exception as exc:
        logger.error("SocketIO handler registration failed: %s", exc)
        return False


# ─────────────────────────────────────────────────────────────────────
# USAGE IN create_app():
# ─────────────────────────────────────────────────────────────────────
#
# from app import create_app
# from initialization import initialize_mdr_enhancements, register_socketio_handlers
#
# app = create_app()
#
# with app.app_context():
#     initialize_mdr_enhancements()
#
# register_socketio_handlers(app.extensions['socketio'])


# ─────────────────────────────────────────────────────────────────────
# TESTING & VALIDATION
# ─────────────────────────────────────────────────────────────────────

def validate_system():
    """Run validation checks on all components."""
    logger.info("Running system validation checks...")
    
    checks_passed = 0
    checks_total = 0

    # Check 1: Database connectivity
    checks_total += 1
    try:
        from app import mongo
        mongo.db.patients.find_one()
        logger.info("✓ Database connectivity OK")
        checks_passed += 1
    except Exception as exc:
        logger.error("✗ Database connectivity FAILED: %s", exc)

    # Check 2: Face recognition cache
    checks_total += 1
    try:
        from services.face_recognition_cache import get_cached_patient_count
        count = get_cached_patient_count()
        if count > 0:
            logger.info("✓ Face recognition cache OK (%d patients)", count)
            checks_passed += 1
        else:
            logger.warning("⚠ Face recognition cache empty (normal on first start)")
            checks_passed += 1
    except Exception as exc:
        logger.error("✗ Face recognition cache FAILED: %s", exc)

    # Check 3: Photo storage
    checks_total += 1
    try:
        from services.photo_service import get_storage_stats
        stats = get_storage_stats()
        logger.info("✓ Photo storage OK (%d photos, %.1f MB)", 
                   stats["total_patient_photos"], stats["total_size_mb"])
        checks_passed += 1
    except Exception as exc:
        logger.error("✗ Photo storage FAILED: %s", exc)

    # Check 4: Patient model
    checks_total += 1
    try:
        from models.patient_model import Patient
        patients = Patient.get_all_active()
        logger.info("✓ Patient model OK (%d active patients)", len(patients))
        checks_passed += 1
    except Exception as exc:
        logger.error("✗ Patient model FAILED: %s", exc)

    # Check 5: Contact service
    checks_total += 1
    try:
        from services.enhanced_contact_service import init_session, cleanup_session
        test_session = "test_session_" + str(time.time())
        init_session(test_session)
        cleanup_session(test_session)
        logger.info("✓ Contact service OK")
        checks_passed += 1
    except Exception as exc:
        logger.error("✗ Contact service FAILED: %s", exc)

    logger.info("━" * 70)
    logger.info("VALIDATION COMPLETE: %d/%d checks passed", checks_passed, checks_total)
    logger.info("━" * 70)
    
    return checks_passed == checks_total


if __name__ == "__main__":
    # For standalone testing
    import sys
    sys.path.insert(0, "/path/to/mdr_backend")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s"
    )

    logger = logging.getLogger(__name__)
    
    logger.info("Running MDR system validation...")
    if validate_system():
        logger.info("✓ All systems ready!")
    else:
        logger.error("✗ System validation failed!")
