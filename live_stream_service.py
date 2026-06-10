"""
services/live_stream_service.py — Real-time webcam analysis.
When 2+ people are visible: match registered MDR patients and monitor close contacts.
 
FIXES applied (v3):
  1. DISTANCE: Real-world meter conversion using bounding-box height as a proxy
     for person height (assumed ~1.7 m).  Replaces the pixel-only calculation
     that was returning distances of 200-400 "meters".
  2. ALERTS fire for MEDIUM risk and above (score >= 0.30), not just High/Critical.
  3. Alert cooldown is now per-contact-pair + risk-level so the same pair can
     re-alert after the cooldown window (was silently blocked by recorded_contacts).
  4. broadcast_alert_to_role fallback: if _user_sessions is empty (no registered
     browser sockets) we fall back to a global socketio.emit("new_alert") so the
     dashboard always receives the alert.
  5. register_user_session is called from the SocketIO connect handler so admin /
     doctor browsers are tracked from the moment they open the dashboard.
"""
 
import logging
import math
from datetime import datetime
from typing import Dict, List, Optional, Tuple
 
import numpy as np
 
logger = logging.getLogger(__name__)
 
# Per Socket.IO client session state
_sessions: Dict[str, dict] = {}
 
# How long (seconds) before an unseen track is dropped
_TRACK_TTL = 3.0
# Max centre-pixel distance to match the same person across frames
_MATCH_RADIUS = 90
# Re-run face recognition every N frames even for already-identified tracks
_REIDENTIFY_INTERVAL = 60
# Number of consistent high-confidence matches required before confirming.
_CONFIRM_VOTES = 1
# Cosine similarity threshold for face matching
_MATCH_THRESHOLD = 0.68
# Attempt face recognition every frame for unidentified tracks
_FACE_DETECT_INTERVAL = 1
 
# ── Assumed average person height in metres (used for pixel→metre conversion) ──
_PERSON_HEIGHT_M = 1.70
 
 
def _get_session(sid: str) -> dict:
    if sid not in _sessions:
        _sessions[sid] = {
            "tracks": {},
            "next_id": 1,
            "contact_frames": {},
            "recorded_contacts": set(),
            "contact_progress_at": {},
            "frame_index": 0,
            "last_alert_at": {},
            "sid": sid,          # stored so capture service can log it
        }
    return _sessions[sid]
 
 
def clear_session(sid: str) -> None:
    _sessions.pop(sid, None)
 
 
def _centroid(bbox: Tuple[int, int, int, int]) -> Tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
 
 
def _iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)
 
 
def _assign_tracks(session: dict, detections: list, now: float) -> List[dict]:
    """Map YOLO boxes to stable track IDs using IOU / centre distance."""
    tracks = session["tracks"]
    assigned = []
 
    for det in detections:
        x1, y1, x2, y2, conf = det
        if float(conf) < 0.45:
            continue
        bbox = (int(x1), int(y1), int(x2), int(y2))
        cx, cy = _centroid(bbox)
 
        best_id    = None
        best_score = 0.0
        for tid, tr in tracks.items():
            if now - tr["last_seen"] > _TRACK_TTL:
                continue
            iou  = _iou(bbox, tr["bbox"])
            tcx, tcy = _centroid(tr["bbox"])
            dist = math.hypot(cx - tcx, cy - tcy)
            score = iou * 2.0 + max(0.0, 1.0 - dist / _MATCH_RADIUS)
            if score > best_score and (iou > 0.15 or dist < _MATCH_RADIUS):
                best_score = score
                best_id    = tid
 
        if best_id is None:
            best_id = f"T{session['next_id']}"
            session["next_id"] += 1
            tracks[best_id] = {
                "bbox":           bbox,
                "last_seen":      now,
                "patient":        None,
                "patient_name":   "",
                "is_mdr":         False,
                "confidence":     0.0,
                "frames_seen":    0,
                "last_id_frame":  -999,
                "_vote_history":  [],
            }
        else:
            tracks[best_id]["bbox"]      = bbox
            tracks[best_id]["last_seen"] = now
 
        tracks[best_id]["frames_seen"] = tracks[best_id].get("frames_seen", 0) + 1
        tracks[best_id]["track_id"]    = best_id
        tracks[best_id]["det_confidence"] = float(conf)
        assigned.append(tracks[best_id])
 
    # Drop stale tracks
    stale = [tid for tid, tr in tracks.items() if now - tr["last_seen"] > _TRACK_TTL]
    for tid in stale:
        tracks.pop(tid, None)
 
    return assigned
 
 
# ── FIX 1: Accurate pixel → metre distance conversion ───────────────────────
def _bbox_distance_meters(
    b1: Tuple[int, int, int, int],
    b2: Tuple[int, int, int, int],
    frame_shape: tuple,
) -> float:
    """
    Estimate real-world distance between two people from their bounding boxes.
 
    Strategy
    --------
    We use the taller person's bounding-box height as a reference ruler.
    A standing adult is ~1.70 m tall, so:
 
        pixels_per_metre = bbox_height_px / 1.70
 
    Then we measure the horizontal gap between the two box edges (not centre-to-
    centre, which double-counts body width) and convert to metres.
 
    This is a single-camera monocular estimate and will have ~20-30% error
    depending on camera angle and lens focal length, but it is correct in order
    of magnitude (1 m ≈ 1 m, not 200 m like a raw pixel count).
    """
    x1a, y1a, x2a, y2a = b1
    x1b, y1b, x2b, y2b = b2
 
    # Height of each bounding box in pixels
    h_a = max(1, y2a - y1a)
    h_b = max(1, y2b - y1b)
 
    # Use the taller box as the reference ruler (less likely to be a partial crop)
    ref_height_px = max(h_a, h_b)
    pixels_per_metre = ref_height_px / _PERSON_HEIGHT_M
 
    # Horizontal gap between the nearest edges of the two boxes
    right_a, left_b  = x2a, x1b
    right_b, left_a  = x2b, x1a
 
    if left_b >= right_a:          # b is to the right of a
        gap_px = left_b - right_a
    elif left_a >= right_b:        # a is to the right of b
        gap_px = left_a - right_b
    else:                          # boxes overlap horizontally
        gap_px = 0.0
 
    # Vertical gap (height difference between closest edges)
    bottom_a, top_b = y2a, y1b
    bottom_b, top_a = y2b, y1a
 
    if top_b >= bottom_a:
        v_gap_px = top_b - bottom_a
    elif top_a >= bottom_b:
        v_gap_px = top_a - bottom_b
    else:
        v_gap_px = 0.0
 
    # Euclidean gap in pixels, then convert
    gap_px_total = math.hypot(gap_px, v_gap_px)
    distance_m   = gap_px_total / pixels_per_metre
 
    # Clamp to a sensible ward range (0.0 – 10.0 m)
    distance_m = max(0.0, min(distance_m, 10.0))
 
    logger.debug(
        "Distance calc: ref_h=%dpx → %.3f px/m | gap=%.1fpx → %.2fm",
        ref_height_px, pixels_per_metre, gap_px_total, distance_m,
    )
    return round(distance_m, 3)
 
 
def _identify_patients(
    frame_small: np.ndarray,
    tracks: List[dict],
    registered_patients: list,
    frame_index: int,
    frame_full: np.ndarray = None,
) -> None:
    """Face-match registered patients on each track (mutates track dicts in place)."""
    if not registered_patients:
        return
 
    try:
        from services.face_service import extract_face_from_frame, match_face
    except Exception as exc:
        logger.debug("identify imports failed: %s", exc)
        return
 
    h_small, w_small = frame_small.shape[:2]
 
    use_full = frame_full is not None
    if use_full:
        h_full, w_full = frame_full.shape[:2]
        sx = w_full / w_small
        sy = h_full / h_small
    else:
        h_full, w_full = h_small, w_small
        sx, sy = 1.0, 1.0
 
    for tr in tracks:
        track_id = tr["track_id"]
 
        frames_since_id = frame_index - tr.get("last_id_frame", -999)
        already_confirmed = tr.get("is_mdr") and tr.get("patient") is not None
        if already_confirmed and frames_since_id < _REIDENTIFY_INTERVAL:
            continue
 
        x1s, y1s, x2s, y2s = tr["bbox"]
        x1 = max(0, int(x1s * sx))
        y1 = max(0, int(y1s * sy))
        x2 = min(w_full, int(x2s * sx))
        y2 = min(h_full, int(y2s * sy))
 
        if y2 <= y1 or x2 <= x1:
            continue
        if (y2 - y1) < 40 or (x2 - x1) < 30:
            continue
 
        source = frame_full if use_full else frame_small
        roi = source[y1:y2, x1:x2]
 
        embeddings = extract_face_from_frame(roi)
        if not embeddings:
            continue
        embedding = embeddings[0]
 
        result = match_face(embedding, registered_patients, threshold=_MATCH_THRESHOLD)
 
        if result:
            patient    = result["patient"]
            confidence = result["confidence"]
 
            vote_history = tr.setdefault("_vote_history", [])
            vote_history.append({"pid": patient.id, "conf": confidence})
            if len(vote_history) > _CONFIRM_VOTES:
                vote_history[:] = vote_history[-_CONFIRM_VOTES:]
 
            if len(vote_history) >= _CONFIRM_VOTES:
                all_same = all(v["pid"] == patient.id for v in vote_history)
                avg_conf = sum(v["conf"] for v in vote_history) / len(vote_history)
 
                if all_same and avg_conf >= _MATCH_THRESHOLD:
                    prev_conf = tr.get("confidence", 0.0)
                    if (
                        tr.get("patient") is not None
                        and tr["patient"].id != patient.id
                        and avg_conf < prev_conf + 0.05
                    ):
                        continue
 
                    tr["patient"]       = patient
                    tr["patient_name"]  = patient.name
                    tr["is_mdr"]        = True
                    tr["confidence"]    = round(avg_conf, 4)
                    tr["last_id_frame"] = frame_index
                    logger.info(
                        "Track %s CONFIRMED as MDR patient: %s (avg_conf=%.3f)",
                        track_id, patient.name, avg_conf,
                    )
        else:
            tr.setdefault("_vote_history", []).clear()
            if tr.get("confidence", 0.0) < _MATCH_THRESHOLD:
                tr["patient"]      = None
                tr["patient_name"] = ""
                tr["is_mdr"]       = False
                tr["confidence"]   = 0.0
 
 
# ── FIX 2 & 3: Alert every cooldown window per pair+level, and notify even
#               when _user_sessions is empty (global broadcast fallback) ────────
def _fire_alert(
    session: dict,
    key: tuple,
    risk_level: str,
    risk_score: float,
    patient,
    other_tid: str,
    other_bbox: Tuple[int, int, int, int],
    duration_s: float,
    dist_m: float,
    shap_reasons: list,
    socketio,
    ward: str,
    camera_id: str,
    frame: np.ndarray = None,
    cooldown_seconds: int = 120,
) -> bool:
    """
    Fire an alert for a contact pair if:
      - risk_level is Medium, High, or Critical  (score >= 0.30)
      - the pair has not been alerted at this level within cooldown_seconds
 
    Also captures and saves the at-risk person's image + logs to CSV.
 
    Returns True if the alert was sent.
    """
    if risk_score < 0.30:
        return False
 
    # Per-pair + per-level cooldown key so Medium doesn't block High
    alert_key = f"{key[0]}_{key[1]}_{risk_level}"
    last_alert_at = session.get("last_alert_at", {})
    last = last_alert_at.get(alert_key)
    if last:
        elapsed = (datetime.utcnow() - last).total_seconds()
        if elapsed < cooldown_seconds:
            logger.debug("Alert on cooldown: %s (%.0fs remaining)", alert_key, cooldown_seconds - elapsed)
            return False
 
    # ── Capture at-risk person image + log to CSV ─────────────────────────
    image_path = None
    if frame is not None:
        try:
            from services.at_risk_capture_service import capture_at_risk_person
            image_path = capture_at_risk_person(
                frame=frame,
                bbox=other_bbox,
                track_id=other_tid,
                risk_level=risk_level,
                risk_score=risk_score,
                distance_meters=dist_m,
                duration_seconds=duration_s,
                mdr_patient_name=patient.name,
                session_id=session.get("sid", "unknown"),
                ward=ward,
                camera_id=camera_id,
            )
            if image_path:
                logger.info("At-risk person %s captured → %s", other_tid, image_path)
        except Exception as exc:
            logger.error("at_risk_capture error: %s", exc)
 
    # Build message
    emoji_map = {"Critical": "🔴", "High": "🟠", "Medium": "🟡"}
    emoji     = emoji_map.get(risk_level, "⚠️")
    alert_type_map = {"Critical": "critical_risk", "High": "high_risk", "Medium": "medium_risk"}
    alert_type = alert_type_map.get(risk_level, "medium_risk")
 
    alert_msg = (
        f"{emoji} {risk_level.upper()} RISK — {patient.name} "
        f"in contact with Person {other_tid} "
        f"for {duration_s:.0f}s at {dist_m:.2f}m "
        f"(Risk: {round(risk_score * 100)}%)"
    )
 
    # ── Persist to DB + push via notification_service ─────────────────────
    from services.alert_service import trigger_alert
    trigger_alert(
        alert_type=alert_type,
        entity_key=f"live_{alert_key}",
        message=alert_msg,
        risk_score=risk_score,
        extra={
            "risk_level":   risk_level,
            "patient_name": patient.name,
            "patient_id":   str(patient.patient_id or patient.id),
            "contact_with": f"Person {other_tid}",
            "duration_s":   duration_s,
            "distance_m":   dist_m,
            "shap_reasons": shap_reasons,
            "ward":         ward,
            "camera_id":    camera_id,
            "image_path":   image_path,
        },
        socketio=socketio,
        cooldown_seconds=cooldown_seconds,
    )
 
    # ── FIX 3: Global broadcast fallback so dashboard always gets the event ─
    # trigger_alert → broadcast_alert_to_role only reaches registered sessions.
    # The direct emit below ensures the browser receives it regardless.
    if socketio:
        socketio.emit("new_alert", {
            "message":      alert_msg,
            "risk_score":   round(risk_score, 4),
            "risk_level":   risk_level,
            "alert_type":   alert_type,
            "severity":     risk_level,
            "patient_name": patient.name,
            "contact_with": f"Person {other_tid}",
            "duration_s":   round(duration_s, 1),
            "distance_m":   round(dist_m, 2),
            "image_path":   image_path,
            "timestamp":    datetime.utcnow().isoformat(),
        })
        logger.warning(
            "ALERT EMITTED [%s]: %s ↔ Person %s | dist=%.2fm | dur=%.0fs | risk=%.0f%%",
            risk_level, patient.name, other_tid, dist_m, duration_s, risk_score * 100,
        )
 
    # Record cooldown
    session.setdefault("last_alert_at", {})[alert_key] = datetime.utcnow()
    return True
 
 
def _check_contacts(
    session: dict,
    tracks: List[dict],
    frame_shape: tuple,
    ward: str,
    camera_id: str,
    socketio,
    frame: np.ndarray = None,
) -> Tuple[List[dict], List[dict], int]:
    """
    When 2+ people: measure pairwise distance; record MDR↔other contacts.
    Returns (active_contacts, new_events, contacts_saved_count).
    """
    from services.threshold_service import get_effective_thresholds
    from services.risk_service import predict_risk
    from app import mongo
 
    active: List[dict] = []
    events: List[dict] = []
    saved = 0
 
    if len(tracks) < 2:
        return active, events, saved
 
    mdr_tracks = [t for t in tracks if t.get("is_mdr") and t.get("patient")]
    if not mdr_tracks:
        return active, events, saved
 
    frame_fps       = 2.0
    thresholds      = get_effective_thresholds(ward=ward or "general_ward")
    max_distance    = float(thresholds.get("distance_meters", 2.0))
    min_duration    = float(thresholds.get("duration_seconds", 30))
    high_risk_score = float(thresholds.get("high_risk_score", 0.61))
    zone_mult       = 1.5
 
    for mdr_tr in mdr_tracks:
        patient  = mdr_tr["patient"]
        mdr_tid  = mdr_tr["track_id"]
 
        for other in tracks:
            other_tid = other["track_id"]
            if other_tid == mdr_tid:
                continue
 
            # ── FIX 1: use the corrected metre-based distance ─────────────
            dist_m = _bbox_distance_meters(mdr_tr["bbox"], other["bbox"], frame_shape)
            key    = (mdr_tid, other_tid)
 
            if dist_m <= max_distance:
                session["contact_frames"][key] = session["contact_frames"].get(key, 0) + 1
                duration_s = session["contact_frames"][key] / frame_fps
                active.append({
                    "mdr_name":         patient.name,
                    "mdr_track":        mdr_tid,
                    "other_track":      other_tid,
                    "distance_meters":  round(dist_m, 2),
                    "duration_seconds": round(duration_s, 1),
                })
 
                # Progress events every 5 s
                bucket      = int(duration_s // 5)
                last_bucket = session["contact_progress_at"].get(key, -1)
                if duration_s >= 5 and bucket > last_bucket:
                    session["contact_progress_at"][key] = bucket
                    events.append({
                        "type":             "contact_progress",
                        "message":          (
                            f"Contact: {patient.name} ↔ Person {other_tid} "
                            f"({duration_s:.0f}s, {dist_m:.2f}m)"
                        ),
                        "duration_seconds": duration_s,
                        "distance_meters":  dist_m,
                    })
 
                # ── FIX 2: Record contact to DB once per pair, but re-alert
                #           every cooldown window per risk level ─────────────
                if duration_s >= min_duration:
                    risk_features = {
                        "contact_duration_seconds": float(duration_s),
                        "distance_meters":          float(dist_m),
                        "mask_status":              0,
                        "zone_multiplier":          zone_mult,
                        "mdr_patient_present":      1,
                        "repeated_contact_count":   session["contact_frames"][key],
                        "same_room_duration":       float(duration_s),
                        "ventilation_score":        0.5,
                    }
                    risk_pred    = predict_risk(risk_features)
                    risk_score   = float(risk_pred.get("risk_score", 0.0))
                    risk_level   = risk_pred.get("risk_level", "Unknown")
                    shap_reasons = risk_pred.get("shap_reasons", [])
 
                    # Save to DB only on first record for this pair
                    if key not in session["recorded_contacts"]:
                        session["recorded_contacts"].add(key)
                        contact_doc = {
                            "timestamp":               datetime.utcnow(),
                            "mdr_patient_id":          patient.id,
                            "mdr_patient_name":        patient.name,
                            "person_a_id":             str(patient.patient_id or patient.id),
                            "person_a_name":           patient.name,
                            "person_b_id":             other_tid,
                            "person_b_name":           f"Person {other_tid}",
                            "person_b_is_mdr":         False,
                            "duration_seconds":        round(duration_s, 2),
                            "contact_duration_seconds": duration_s,
                            "distance_meters":         round(dist_m, 2),
                            "mask_status":             0,
                            "zone_multiplier":         zone_mult,
                            "mdr_patient_present":     1,
                            "repeated_contact_count":  session["contact_frames"][key],
                            "same_room_duration":      duration_s,
                            "ventilation_score":       0.5,
                            "risk_score":              round(risk_score, 4),
                            "risk_level":              risk_level,
                            "shap_reasons":            shap_reasons,
                            "zone":                    ward or "general_ward",
                            "camera_id":               camera_id or "webcam",
                            "source":                  "live_webcam",
                        }
                        try:
                            mongo.db.contacts.insert_one(contact_doc)
                            saved += 1
                            msg = (
                                f"{risk_level.upper()} contact: {patient.name} with "
                                f"{other_tid} ({duration_s:.0f}s, {dist_m:.2f}m)"
                            )
                            events.append({
                                "type":       "contact_recorded",
                                "message":    msg,
                                "risk_score": risk_score,
                                "risk_level": risk_level,
                            })
                            if socketio:
                                socketio.emit("detection_event", {
                                    "timestamp": datetime.utcnow().isoformat(),
                                    "event":     f"⚠️ {msg}",
                                })
                        except Exception as exc:
                            logger.error("live contact insert error: %s", exc)
 
                    # ── FIX 2: Alert fires for Medium AND above, every cooldown ──
                    if risk_score >= 0.30 and socketio:
                        _fire_alert(
                            session=session,
                            key=key,
                            risk_level=risk_level,
                            risk_score=risk_score,
                            patient=patient,
                            other_tid=other_tid,
                            other_bbox=other["bbox"],
                            duration_s=duration_s,
                            dist_m=dist_m,
                            shap_reasons=shap_reasons,
                            socketio=socketio,
                            ward=ward,
                            camera_id=camera_id,
                            frame=frame,
                            cooldown_seconds=120,
                        )
            else:
                session["contact_frames"].pop(key, None)
 
    # ── Proximity monitoring without confirmed MDR (unchanged) ───────────────
    if not mdr_tracks and len(tracks) >= 2:
        for i, ta in enumerate(tracks):
            for tb in tracks[i + 1:]:
                key    = (ta["track_id"], tb["track_id"])
                dist_m = _bbox_distance_meters(ta["bbox"], tb["bbox"], frame_shape)
                if dist_m <= max_distance:
                    session["contact_frames"][key] = session["contact_frames"].get(key, 0) + 1
                    duration_s = session["contact_frames"][key] / frame_fps
                    active.append({
                        "mdr_name":         "Unknown",
                        "mdr_track":        ta["track_id"],
                        "other_track":      tb["track_id"],
                        "distance_meters":  round(dist_m, 2),
                        "duration_seconds": round(duration_s, 1),
                    })
                else:
                    session["contact_frames"].pop(key, None)
 
    return active, events, saved
 
 
def analyze_live_frame(
    frame_small: np.ndarray,
    sid: str,
    ward: str = "general_ward",
    camera_id: str = "webcam",
    socketio=None,
    frame_full: np.ndarray = None,
) -> dict:
    """
    Run person detection and face-match registered MDR patients (1+ people).
    Close-contact monitoring runs only when 2+ people are in frame.
    """
    from services.detect_service import detect_persons
    from models.patient_model import Patient
 
    now     = datetime.utcnow().timestamp()
    session = _get_session(sid)
    session["frame_index"] = session.get("frame_index", 0) + 1
    frame_index = session["frame_index"]
 
    detections   = detect_persons(frame_small)
    tracks       = _assign_tracks(session, detections, now)
    person_count = len(tracks)
 
    registered_patients: list = []
    mdr_detected     = 0
    mdr_patient_name = ""
    active_contacts: List[dict] = []
    contact_events:  List[dict] = []
    contacts_saved   = 0
 
    if person_count >= 1:
        try:
            from services.face_recognition_cache import refresh_embedding_cache
            refresh_embedding_cache()
        except Exception:
            pass
 
        registered_patients = Patient.get_all_active()
        if registered_patients:
            _identify_patients(
                frame_small, tracks, registered_patients, frame_index,
                frame_full=frame_full,
            )
            mdr_tracks   = [t for t in tracks if t.get("is_mdr")]
            mdr_detected = len(mdr_tracks)
            if mdr_tracks:
                mdr_patient_name = mdr_tracks[0].get("patient_name", "")
 
    if person_count >= 2 and mdr_detected > 0:
        # Pass full-res frame for higher quality captures; fall back to small
        capture_frame = frame_full if frame_full is not None else frame_small
        active_contacts, contact_events, contacts_saved = _check_contacts(
            session, tracks, frame_small.shape, ward, camera_id, socketio,
            frame=capture_frame,
        )
 
    payload_detections = []
    for tr in tracks:
        is_mdr   = bool(tr.get("is_mdr"))
        pname    = tr.get("patient_name", "")
        conf     = tr.get("confidence", 0.0)
        det_conf = tr.get("det_confidence", conf)
        label    = f"MDR: {pname} ({round(conf * 100)}%)" if (is_mdr and pname) else f"Person {tr['track_id']}"
 
        payload_detections.append({
            "x1":           tr["bbox"][0],
            "y1":           tr["bbox"][1],
            "x2":           tr["bbox"][2],
            "y2":           tr["bbox"][3],
            "confidence":   round(conf, 4),
            "track_id":     tr["track_id"],
            "label":        label,
            "is_mdr":       is_mdr,
            "patient_name": pname,
            "risk_score":   0.95 if is_mdr else 0.0,
        })
 
    return {
        "timestamp":                 datetime.utcnow().isoformat(),
        "persons_detected":          person_count,
        "mdr_detected":              mdr_detected,
        "mdr_candidates":            mdr_detected,
        "mdr_patient_name":          mdr_patient_name,
        "registered_patients_count": len(registered_patients),
        "multi_person":              person_count >= 2,
        "active_contacts":           active_contacts,
        "contact_events":            contact_events,
        "contacts_saved":            contacts_saved,
        "fps":                       2.0,
        "detections":                payload_detections,
        "status":                    "ok",
    }
