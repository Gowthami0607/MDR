"""
utils/security.py — Input sanitisation and security helpers.
"""

import html
import logging
import re

logger = logging.getLogger(__name__)


def sanitise_string(value: str, max_length: int = 255) -> str:
    """
    Strip HTML, trim whitespace, and enforce a max length.
    Safe to use for form inputs before storing to MongoDB.
    """
    if not isinstance(value, str):
        return ""
    cleaned = html.escape(value.strip())
    return cleaned[:max_length]


def is_valid_email(email: str) -> bool:
    """Simple regex check for a well-formed email address."""
    pattern = r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$"
    return bool(re.match(pattern, email or ""))


def is_strong_password(password: str) -> bool:
    """
    Require at least 8 characters.
    (Extend with digit/uppercase checks if needed.)
    """
    return isinstance(password, str) and len(password) >= 8


def validate_file_extension(filename: str, allowed: set) -> bool:
    """Return True if the filename has an allowed extension."""
    if not filename or "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[-1].lower()
    return ext in allowed
