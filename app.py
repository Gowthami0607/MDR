"""
app.py — Flask application factory for MDR AI System.
Uses the factory pattern so the app can be created with different configs
(development, production, testing) without restarting.
"""
 
import logging
import os
 
from flask import Flask, redirect, url_for
from flask_jwt_extended import JWTManager
from flask_login import LoginManager
from flask_pymongo import PyMongo
from flask_socketio import SocketIO
from flask_wtf.csrf import CSRFProtect
 
from config import get_config
 
# ── Extension singletons (initialised later in create_app) ────────────────────
mongo    = PyMongo()
jwt      = JWTManager()
login_manager = LoginManager()
socketio = SocketIO()
csrf     = CSRFProtect()
 
# ── Module-level logger ───────────────────────────────────────────────────────
logger = logging.getLogger(__name__)
 
 
def create_app(config_class=None):
    """
    Application factory.
    Call this function to get a fully configured Flask app instance.
    """
    # Set template and static folders to use frontend assets
    template_dir = os.path.join(os.path.dirname(__file__), "..", "mdr_frontend", "templates")
    static_dir = os.path.join(os.path.dirname(__file__), "..", "mdr_frontend", "static")
    app = Flask(__name__, template_folder=template_dir, static_folder=static_dir)
 
    # ── Load config ───────────────────────────────────────────────────────────
    cfg = config_class or get_config()
    app.config.from_object(cfg)
    cfg.init_app(app)
 
    # ── Setup logging ─────────────────────────────────────────────────────────
    _configure_logging(app)
 
    # ── Initialise extensions ─────────────────────────────────────────────────
    mongo.init_app(app)
    jwt.init_app(app)
    csrf.init_app(app)
    socketio.init_app(
        app,
        async_mode=app.config["SOCKETIO_ASYNC_MODE"],
        cors_allowed_origins="*",
        logger=False,
        engineio_logger=False,
    )
 
    # ── Register SocketIO connect/disconnect handlers ─────────────────────────
    # Wires up role-based session tracking so alerts reach admin/doctor/super_admin.
    # MUST be called after socketio.init_app().
    from routes.socket_events import register_socket_events
    register_socket_events(socketio)
 
    # ── Login Manager ─────────────────────────────────────────────────────────
    login_manager.login_view = "auth.login"
    login_manager.login_message = "Please log in to access this page."
    login_manager.login_message_category = "warning"
    login_manager.init_app(app)
 
    # ── User loader for Flask-Login ───────────────────────────────────────────
    from models.user_model import User
 
    @login_manager.user_loader
    def load_user(user_id):
        """Load a user object from the database by ID (called on every request)."""
        try:
            return User.get_by_id(user_id)
        except Exception as exc:
            logger.error("user_loader error: %s", exc)
            return None
 
    # ── Register Blueprints ───────────────────────────────────────────────────
    _register_blueprints(app)
 
    # ── Initialize database indexes (for fast queries) ────────────────────────
    with app.app_context():
        _create_database_indexes()
        try:
            from services.patient_store_service import (
                restore_patients_to_mongo,
                sync_all_patients_to_backup,
            )
            restored = restore_patients_to_mongo()
            synced = sync_all_patients_to_backup()
            logger.info(
                "Patient persistence: restored=%d from backup, synced=%d to backup",
                restored,
                synced,
            )
        except Exception as exc:
            logger.warning("Patient backup sync skipped: %s", exc)
 
        # Initialize MDR system enhancements
        try:
            from initialization import initialize_mdr_enhancements
            initialize_mdr_enhancements()
        except Exception as exc:
            logger.warning("MDR system initialization skipped: %s", exc)
 
    # ── Root redirect ─────────────────────────────────────────────────────────
    @app.route("/")
    def index():
        return redirect(url_for("auth.login"))
 
    # ── Error handlers ────────────────────────────────────────────────────────
    _register_error_handlers(app)
 
    logger.info("MDR AI System started in %s mode", app.config.get("ENV", "default"))
    return app
 
 
# ── Private helpers ───────────────────────────────────────────────────────────
 
def _configure_logging(app: Flask) -> None:
    """Set up structured logging for the whole application."""
    log_level = logging.DEBUG if app.config.get("DEBUG") else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
 
 
def _register_blueprints(app: Flask) -> None:
    """Import and register all route blueprints."""
    try:
        from routes.auth_routes      import auth_bp
        from routes.dashboard_routes import dashboard_bp
        from routes.admin_routes     import admin_bp
        from routes.report_routes    import report_bp
        from routes.api_routes       import api_bp
        from routes.api_patient_routes import api_patient_bp
 
        app.register_blueprint(auth_bp,       url_prefix="/auth")
        app.register_blueprint(dashboard_bp,  url_prefix="/dashboard")
        app.register_blueprint(admin_bp,      url_prefix="/admin")
        app.register_blueprint(report_bp,     url_prefix="/reports")
        app.register_blueprint(api_bp,        url_prefix="/api/v1")
        app.register_blueprint(api_patient_bp, url_prefix="/api/v1/patients")

        # ── MDR Risk Prediction Blueprint (NEW) ───────────────────────────
        from routes.mdr_routes import mdr_bp
        app.register_blueprint(mdr_bp)   # prefix is /mdr (defined in blueprint)

        logger.info("All blueprints registered successfully.")
    except ImportError as exc:
        logger.error("Blueprint import error: %s", exc)
        raise
 
 
def _register_error_handlers(app: Flask) -> None:
    """Register custom HTTP error pages."""
    from flask import render_template
 
    @app.errorhandler(403)
    def forbidden(e):
        return render_template("errors/403.html"), 403
 
    @app.errorhandler(404)
    def not_found(e):
        return render_template("errors/404.html"), 404
 
    @app.errorhandler(500)
    def server_error(e):
        logger.error("500 error: %s", e)
        return render_template("errors/500.html"), 500
 
 
def _create_database_indexes() -> None:
    """Create essential database indexes for fast queries (especially for authentication)."""
    try:
        # ── USER AUTHENTICATION ──────────────────────────────────────────────────
        mongo.db.users.create_index("email", unique=True, background=True)
 
        # ── PATIENT RECORDS (MDR Database) ───────────────────────────────────────
        try:
            mongo.db.patients.create_index(
                [("patient_id", 1)],
                unique=True,
                background=True,
                partialFilterExpression={"patient_id": {"$type": "string"}},
            )
        except Exception as exc:
            logger.warning("Unique patient_id index skipped: %s", exc)
            mongo.db.patients.create_index(
                [("patient_id", 1)],
                background=True,
                name="patient_id_lookup",
            )
 
        mongo.db.patients.create_index([("is_active", 1)], background=True, name="active_patients_lookup")
        mongo.db.patients.create_index([("is_active", 1), ("ward", 1)], background=True, name="active_patients_by_ward")
        mongo.db.patients.create_index([("photo_file_id", 1)], background=True, name="patients_with_photos")
 
        # ── CONTACT EVENTS ───────────────────────────────────────────────────────
        mongo.db.contacts.create_index([("timestamp", -1)], background=True, name="recent_contacts")
        mongo.db.contacts.create_index([("risk_score", -1)], background=True, name="high_risk_contacts")
        mongo.db.contacts.create_index([("person_a_id", 1), ("timestamp", -1)], background=True, name="patient_contact_history")
        mongo.db.contacts.create_index([("risk_level", 1), ("timestamp", -1)], background=True, name="contacts_by_risk_level")
        mongo.db.contacts.create_index([("timestamp", -1), ("camera_id", 1)], background=True, name="contacts_by_camera_time")
 
        # ── ALERTS ───────────────────────────────────────────────────────────────
        mongo.db.alerts.create_index([("timestamp", -1)], background=True, name="recent_alerts")
        mongo.db.alerts.create_index([("type", 1), ("timestamp", -1)], background=True, name="alerts_by_type")
        mongo.db.alerts.create_index([("read", 1), ("timestamp", -1)], background=True, name="unread_alerts")
 
        # ── TEXT SEARCH ──────────────────────────────────────────────────────────
        try:
            mongo.db.patients.create_index(
                [("name", "text"), ("patient_id", "text")],
                background=True,
                name="patient_text_search",
            )
        except Exception as exc:
            logger.debug("Text search index creation skipped: %s", exc)
 
        logger.info("✓ Database indexes created successfully (optimized for MDR face recognition)")
    except Exception as exc:
        logger.warning("Database index creation warning: %s", exc)