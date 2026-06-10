"""
services/contact_service.py — Detects close-contact interactions between tracked persons.
Monitors pairwise distances and durations; triggers risk prediction when thresholds are met.
"""

import logging
import math
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)

# ── Zone definitions — adjust to your hospital floor plan ────────────────────
ZONE_MULTIPLIERS = {
    "icu":           2.5,
    "isolation":     2.0,
    "general_ward":  1.5,
    "corridor":      1.0,
    "lobby":         1.0,
}

# ── In-memory contact state (resets on restart — persist to DB via save) ─────
# {(id_a, id_b): {"start": datetime, "last_seen": datetime, "count": int}}
_active_contacts: Dict[Tuple, dict] = defaultdict(
    lambda: {"start": None, "last_seen": None, "count": 0}
)


def _pair_key(a: str, b: str) -> Tuple[str, str]:
    """Canonical pair key so (a,b) == (b,a)."""
    return tuple(sorted([str(a), str(b)]))


def update_contacts(
    tracks: list,
    mdr_track_ids: List[str],
    frame_width: int = 1280,
    real_width_metres: float = 6.0,
    distance_threshold: float = 2.0,
    current_zone: str = "general_ward",
) -> List[dict]:
    """
    Called every frame. Checks every pair of confirmed tracks for close contact.

    Returns a list of completed contact events (duration threshold exceeded and
    the pair is now separated OR still in contact — emitted once per threshold cross).

    Each event dict contains the fields needed by risk_service.predict().
    """
    try:
        from services.tracking_service import get_centroid, pixel_to_metres

        now = datetime.utcnow()
        scale = real_width_metres / frame_width
        zone_mult = ZONE_MULTIPLIERS.get(current_zone, 1.0)

        # Build {track_id: centroid_metres}
        positions: Dict[str, Tuple[float, float]] = {}
        for track in tracks:
            tid = str(track.track_id)
            cx, cy = get_centroid(track)
            positions[tid] = (cx * scale, cy * scale)   # convert to metres

        completed_events: List[dict] = []
        ids = list(positions.keys())

        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                id_a, id_b = ids[i], ids[j]
                key = _pair_key(id_a, id_b)

                ax, ay = positions[id_a]
                bx, by = positions[id_b]
                dist = math.sqrt((ax - bx) ** 2 + (ay - by) ** 2)

                if dist <= distance_threshold:
                    # Pair is in contact
                    state = _active_contacts[key]
                    if state["start"] is None:
                        state["start"] = now
                        state["count"] += 1
                        logger.debug("Contact started: %s ↔ %s (%.2f m)", id_a, id_b, dist)
                    state["last_seen"] = now

                    duration = (now - state["start"]).total_seconds()
                    mdr_present = int(id_a in mdr_track_ids or id_b in mdr_track_ids)

                    # Emit event for risk prediction every 30 s of contact
                    if duration > 0 and int(duration) % 30 == 0:
                        completed_events.append({
                            "person_a_id":            id_a,
                            "person_b_id":            id_b,
                            "contact_duration_seconds": round(duration, 1),
                            "distance_meters":          round(dist, 2),
                            "mask_status":              0,   # updated by vision layer
                            "zone_multiplier":          zone_mult,
                            "mdr_patient_present":      mdr_present,
                            "repeated_contact_count":   state["count"],
                            "same_room_duration":       round(duration, 1),
                            "ventilation_score":        0.5,  # default; can be sensed
                            "zone":                     current_zone,
                        })
                else:
                    # Pair separated — clear active contact
                    if key in _active_contacts and _active_contacts[key]["start"]:
                        state = _active_contacts[key]
                        duration = (now - state["start"]).total_seconds()
                        if duration >= 10:   # only save if meaningful duration
                            mdr_present = int(id_a in mdr_track_ids or id_b in mdr_track_ids)
                            completed_events.append({
                                "person_a_id":            id_a,
                                "person_b_id":            id_b,
                                "contact_duration_seconds": round(duration, 1),
                                "distance_meters":          round(dist, 2),
                                "mask_status":              0,
                                "zone_multiplier":          zone_mult,
                                "mdr_patient_present":      mdr_present,
                                "repeated_contact_count":   state["count"],
                                "same_room_duration":       round(duration, 1),
                                "ventilation_score":        0.5,
                                "zone":                     current_zone,
                            })
                        _active_contacts[key]["start"] = None   # reset

        return completed_events
    except Exception as exc:
        logger.error("update_contacts error: %s", exc)
        return []
