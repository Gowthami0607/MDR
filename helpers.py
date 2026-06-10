"""
utils/helpers.py — Miscellaneous helper utilities.
"""

import logging
import os
from datetime import datetime
from werkzeug.utils import secure_filename

logger = logging.getLogger(__name__)

ALLOWED_IMAGE_EXT = {"png", "jpg", "jpeg", "webp"}
ALLOWED_VIDEO_EXT = {"mp4", "avi", "mov", "mkv"}


def allowed_file(filename: str, kind: str = "image") -> bool:
    """Check if a filename has an allowed extension."""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if kind == "image":
        return ext in ALLOWED_IMAGE_EXT
    elif kind == "video":
        return ext in ALLOWED_VIDEO_EXT
    return False


def save_upload(file_storage, upload_folder: str, kind: str = "image") -> str:
    """
    Save a Werkzeug FileStorage object to disk.
    Returns the saved filename or empty string on failure.
    """
    try:
        if not file_storage or not file_storage.filename:
            return ""
        if not allowed_file(file_storage.filename, kind):
            logger.warning("Rejected upload: %s", file_storage.filename)
            return ""

        filename = secure_filename(file_storage.filename)
        # Prefix with timestamp to avoid collisions
        ts       = datetime.utcnow().strftime("%Y%m%d%H%M%S")
        filename = f"{ts}_{filename}"
        path     = os.path.join(upload_folder, filename)
        file_storage.save(path)
        logger.info("File saved: %s", path)
        return filename
    except Exception as exc:
        logger.error("save_upload error: %s", exc)
        return ""


def risk_badge_class(risk_level: str) -> str:
    """Return a Bootstrap badge class for a given risk level string."""
    mapping = {
        "Low":      "badge bg-success",
        "Medium":   "badge bg-warning text-dark",
        "High":     "badge bg-danger",
        "Critical": "badge bg-dark",
    }
    return mapping.get(risk_level, "badge bg-secondary")


def format_duration(seconds: float) -> str:
    """Convert seconds to a human-readable string like '2m 30s'."""
    try:
        s = int(seconds)
        m, s = divmod(s, 60)
        h, m = divmod(m, 60)
        if h:
            return f"{h}h {m}m {s}s"
        elif m:
            return f"{m}m {s}s"
        return f"{s}s"
    except Exception:
        return str(seconds)
