"""
config.py — Central configuration for MDR AI System
Loads all settings from environment variables with safe defaults.
"""

import os
from datetime import timedelta
from dotenv import load_dotenv

# Load .env file if present
load_dotenv()


class Config:
    """Base configuration shared by all environments."""

    # ── Flask Core ────────────────────────────────────────────────────────────
    SECRET_KEY = os.environ.get("SECRET_KEY", "mdr-ai-secret-change-in-production")
    DEBUG = False
    TESTING = False

    # ── MongoDB ───────────────────────────────────────────────────────────────
    MONGO_URI = os.environ.get(
        "MONGO_URI", "mongodb://localhost:27017/mdr_ai_system"
    )

    # ── JWT ───────────────────────────────────────────────────────────────────
    JWT_SECRET_KEY = os.environ.get("JWT_SECRET_KEY", "jwt-mdr-secret-change-me")
    JWT_ACCESS_TOKEN_EXPIRES = timedelta(hours=8)
    JWT_REFRESH_TOKEN_EXPIRES = timedelta(days=7)

    # ── File Uploads ──────────────────────────────────────────────────────────
    UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "static", "uploads")
    EXPORT_FOLDER = os.path.join(os.path.dirname(__file__), "static", "exports")
    MAX_CONTENT_LENGTH = 50 * 1024 * 1024  # 50 MB
    ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "mp4", "avi", "mov"}

    # ── Session ───────────────────────────────────────────────────────────────
    SESSION_COOKIE_SECURE = False          # Set True in production (HTTPS)
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    PERMANENT_SESSION_LIFETIME = timedelta(hours=8)

    # ── SocketIO ──────────────────────────────────────────────────────────────
    SOCKETIO_ASYNC_MODE = "eventlet"

    # ── ML Model ─────────────────────────────────────────────────────────────
    MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
    MODEL_PATH = os.path.join(MODEL_DIR, "latest_model.pkl")
    RF_MODEL_PATH = os.path.join(MODEL_DIR, "random_forest_v1.pkl")
    XGB_MODEL_PATH = os.path.join(MODEL_DIR, "xgboost_v1.pkl")
    RETRAIN_THRESHOLD = 50  # Retrain when new labeled records exceed this

    # ── AI / CV ───────────────────────────────────────────────────────────────
    YOLO_MODEL = "yolov8n.pt"             # Nano model for speed
    FACE_RECOGNITION_THRESHOLD = 0.75    # Cosine similarity threshold
    CONTACT_DISTANCE_THRESHOLD = 2.0     # Metres
    CONTACT_DURATION_THRESHOLD = 30      # Seconds
    ALERT_COOLDOWN_SECONDS = 300         # 5-min cooldown per entity

    # ── Risk Thresholds ───────────────────────────────────────────────────────
    RISK_LOW = 0.30
    RISK_MEDIUM = 0.60
    RISK_HIGH = 0.80

    # ── Email (placeholder — configure SMTP in .env) ──────────────────────────
    MAIL_SERVER = os.environ.get("MAIL_SERVER", "smtp.gmail.com")
    MAIL_PORT = int(os.environ.get("MAIL_PORT", 587))
    MAIL_USE_TLS = True
    MAIL_USERNAME = os.environ.get("MAIL_USERNAME", "")
    MAIL_PASSWORD = os.environ.get("MAIL_PASSWORD", "")
    ALERT_EMAIL_TO = os.environ.get("ALERT_EMAIL_TO", "admin@hospital.com")

    # ── Hospital Branding ─────────────────────────────────────────────────────
    HOSPITAL_NAME = os.environ.get("HOSPITAL_NAME", "MedGuard Hospital")
    HOSPITAL_LOGO = os.environ.get("HOSPITAL_LOGO", "")

    @staticmethod
    def init_app(app):
        """Called after create_app() to perform extra initialisation."""
        os.makedirs(Config.UPLOAD_FOLDER, exist_ok=True)
        os.makedirs(Config.EXPORT_FOLDER, exist_ok=True)
        os.makedirs(Config.MODEL_DIR, exist_ok=True)


class DevelopmentConfig(Config):
    """Development-specific overrides."""
    DEBUG = True
    SESSION_COOKIE_SECURE = False


class ProductionConfig(Config):
    """Production-specific overrides."""
    DEBUG = False
    SESSION_COOKIE_SECURE = True


class TestingConfig(Config):
    """Test-specific overrides."""
    TESTING = True
    MONGO_URI = "mongodb://localhost:27017/mdr_test"


# ── Config selector ───────────────────────────────────────────────────────────
config_map = {
    "development": DevelopmentConfig,
    "production": ProductionConfig,
    "testing": TestingConfig,
    "default": DevelopmentConfig,
}


def get_config():
    """Return the correct Config class based on FLASK_ENV."""
    env = os.environ.get("FLASK_ENV", "default")
    return config_map.get(env, DevelopmentConfig)
