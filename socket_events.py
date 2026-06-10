"""
routes/socket_events.py  (or wherever your SocketIO handlers live)
 
Add these handlers so admin/doctor browsers are registered the moment
they connect.  Without this, _user_sessions stays empty and
broadcast_alert_to_role can only reach users via the global fallback.
 
HOW TO USE
----------
1. Import and call register_socket_events(socketio) from your app factory
   (app.py / create_app()).
2. Make sure your login system stores role in the Flask session or JWT.
"""
 
import logging
from flask import request, session as flask_session
from flask_socketio import SocketIO
 
from services.notification_service import register_user_session, unregister_user_session
 
logger = logging.getLogger(__name__)
 
 
def register_socket_events(socketio: SocketIO):
    """Wire up connect / disconnect handlers for session tracking."""
 
    @socketio.on("connect")
    def on_connect():
        sid = request.sid
 
        # ── Try Flask session first (standard login) ─────────────────────
        user_id   = flask_session.get("user_id")   or flask_session.get("_id")
        user_role = flask_session.get("user_role")  or flask_session.get("role")
 
        # ── Fallback: JWT passed as query-param ?token=... ────────────────
        if not user_id:
            token = request.args.get("token")
            if token:
                try:
                    from flask_jwt_extended import decode_token
                    decoded   = decode_token(token)
                    user_id   = decoded.get("sub") or decoded.get("identity")
                    user_role = decoded.get("role") or decoded.get("user_role")
                except Exception as exc:
                    logger.debug("JWT decode failed on connect: %s", exc)
 
        if user_id and user_role:
            register_user_session(
                session_id=sid,
                user_id=str(user_id),
                user_role=str(user_role),
            )
            logger.info("Socket connected: sid=%s user=%s role=%s", sid, user_id, user_role)
        else:
            # Unknown/unauthenticated client — still connected but not targeted
            logger.debug("Socket connected (unauthenticated): sid=%s", sid)
 
    @socketio.on("disconnect")
    def on_disconnect():
        sid = request.sid
        user_role = flask_session.get("user_role") or flask_session.get("role")
        unregister_user_session(session_id=sid, user_role=user_role)
        logger.info("Socket disconnected: sid=%s", sid)
 
    # ── Optional: client can self-identify after login ────────────────────
    @socketio.on("register_role")
    def on_register_role(data: dict):
        """
        Client emits:  socket.emit("register_role", {user_id: "...", role: "admin"})
        Use this as a fallback if the session cookie isn't available server-side.
        """
        sid       = request.sid
        user_id   = str(data.get("user_id", "unknown"))
        user_role = str(data.get("role", ""))
        if user_role:
            register_user_session(sid, user_id, user_role)
            logger.info("Role registered via event: sid=%s user=%s role=%s", sid, user_id, user_role)