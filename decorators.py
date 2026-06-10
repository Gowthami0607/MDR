"""
utils/decorators.py — Role-based access control decorators for Flask routes.
Usage:  @admin_required  or  @roles_required("admin", "doctor")
"""

import logging
from functools import wraps

from flask import abort, flash, redirect, url_for
from flask_login import current_user

logger = logging.getLogger(__name__)


def admin_required(f):
    """Allow only admin-tier users."""
    @wraps(f)
    def decorated(*args, **kwargs):
        if not current_user.is_authenticated:
            return redirect(url_for("auth.login"))
        if current_user.role not in ("admin", "super_admin"):
            logger.warning("Forbidden access attempt by %s (%s)",
                           current_user.email, current_user.role)
            flash("Administrator access required.", "danger")
            abort(403)
        return f(*args, **kwargs)
    return decorated


def doctor_or_admin_required(f):
    """Allow clinical users and admin-tier users."""
    @wraps(f)
    def decorated(*args, **kwargs):
        if not current_user.is_authenticated:
            return redirect(url_for("auth.login"))
        if current_user.role not in ("admin", "super_admin", "doctor", "infection_control_officer", "ward_admin"):
            flash("Clinical or Administrator access required.", "danger")
            abort(403)
        return f(*args, **kwargs)
    return decorated


def roles_required(*allowed_roles):
    """
    Flexible decorator factory.
    Example:  @roles_required("admin", "doctor")
    """
    def decorator(f):
        @wraps(f)
        def decorated(*args, **kwargs):
            if not current_user.is_authenticated:
                return redirect(url_for("auth.login"))
            if current_user.role not in allowed_roles:
                flash(f"Access restricted to: {', '.join(allowed_roles)}.", "danger")
                abort(403)
            return f(*args, **kwargs)
        return decorated
    return decorator
