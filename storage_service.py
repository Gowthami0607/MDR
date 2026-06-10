"""
services/storage_service.py — Generic file storage helpers.
Handles safe save, retrieval, and deletion of uploaded files.
"""

import logging
import os
import shutil
from datetime import datetime

from werkzeug.utils import secure_filename

logger = logging.getLogger(__name__)

ALLOWED_IMAGE = {"png", "jpg", "jpeg", "webp"}
ALLOWED_VIDEO = {"mp4", "avi", "mov", "mkv", "webm"}


def save_file(file_storage, folder: str, kind: str = "image") -> str:
    """
    Persist a Werkzeug FileStorage to *folder*.
    Returns saved filename (with timestamp prefix) or "" on failure.
    """
    try:
        allowed = ALLOWED_IMAGE if kind == "image" else ALLOWED_VIDEO
        ext = file_storage.filename.rsplit(".", 1)[-1].lower() if "." in file_storage.filename else ""
        if ext not in allowed:
            logger.warning("Rejected file: %s (ext=%s)", file_storage.filename, ext)
            return ""

        os.makedirs(folder, exist_ok=True)
        ts       = datetime.utcnow().strftime("%Y%m%d%H%M%S%f")
        filename = f"{ts}_{secure_filename(file_storage.filename)}"
        path     = os.path.join(folder, filename)
        file_storage.save(path)
        logger.info("File saved: %s", path)
        return filename
    except Exception as exc:
        logger.error("save_file error: %s", exc)
        return ""


def delete_file(folder: str, filename: str) -> bool:
    """Delete a file from *folder*. Returns True on success."""
    try:
        path = os.path.join(folder, filename)
        if os.path.exists(path):
            os.remove(path)
            logger.info("File deleted: %s", path)
            return True
        return False
    except Exception as exc:
        logger.error("delete_file error: %s", exc)
        return False


def list_exports(export_folder: str) -> list:
    """Return a sorted list of filenames in the exports folder."""
    try:
        files = sorted(os.listdir(export_folder), reverse=True)
        return [f for f in files if not f.startswith(".")]
    except Exception as exc:
        logger.error("list_exports error: %s", exc)
        return []
