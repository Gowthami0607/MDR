"""
services/face_recognition_cache.py — In-memory cache for patient face embeddings.

Loads all active patients and their embeddings from MongoDB into memory
so that live-frame face matching can run quickly without hitting the DB
on every frame.

Provides:
  - refresh_embedding_cache(force=False) — reload from MongoDB
  - match_embedding_to_patient(embedding, threshold, ward_filter) — cosine match
  - get_performance_stats() — cache hit/miss/timing stats
  - initialize_cache() — alias kept for backward compatibility
"""

import logging
import time
import threading
from typing import Optional, Dict, List

import numpy as np

logger = logging.getLogger(__name__)

# ── Cache state ───────────────────────────────────────────────────────────────
_cache_lock = threading.Lock()

# List of dicts: { "patient_id", "name", "ward", "mongo_id", "embeddings": [np.array, ...] }
_cached_patients: List[dict] = []

_last_refresh_time: float = 0.0
_CACHE_TTL_SECONDS = 60.0  # auto-refresh at most every 60s

_stats = {
    "hits": 0,
    "misses": 0,
    "size": 0,
    "total_matches": 0,
    "avg_match_time_ms": 0.0,
    "cached_patients": 0,
    "last_refresh": None,
}


# ── Public API ────────────────────────────────────────────────────────────────

def initialize_cache():
    """
    Initialize or reset the face recognition cache.
    Backward-compatible alias for refresh_embedding_cache(force=True).
    """
    return refresh_embedding_cache(force=True)


def refresh_embedding_cache(force: bool = False) -> int:
    """
    Reload patient embeddings from MongoDB into the in-memory cache.

    Parameters
    ----------
    force : bool
        If True, refresh regardless of TTL.  Otherwise skip if the cache
        was refreshed less than _CACHE_TTL_SECONDS ago.

    Returns
    -------
    int — number of patients cached (with at least one embedding).
    """
    global _cached_patients, _last_refresh_time, _stats

    now = time.time()
    if not force and (now - _last_refresh_time) < _CACHE_TTL_SECONDS:
        return len(_cached_patients)

    try:
        from models.patient_model import Patient

        patients = Patient.get_all_active()
        new_cache: List[dict] = []

        for p in patients:
            raw_embeddings = p.embeddings  # list of lists of floats
            if not raw_embeddings:
                continue

            np_embeddings = []
            for emb in raw_embeddings:
                arr = np.array(emb, dtype=np.float32)
                norm = np.linalg.norm(arr)
                if norm > 1e-10:
                    arr = arr / norm  # unit-normalise for cosine similarity
                np_embeddings.append(arr)

            if np_embeddings:
                new_cache.append({
                    "mongo_id": p.id,
                    "patient_id": p.patient_id,
                    "name": p.name,
                    "ward": p.ward,
                    "embeddings": np_embeddings,
                })

        with _cache_lock:
            _cached_patients = new_cache
            _last_refresh_time = time.time()
            _stats["cached_patients"] = len(new_cache)
            _stats["size"] = len(new_cache)
            _stats["last_refresh"] = _last_refresh_time

        logger.info(
            "Face recognition cache refreshed: %d patients with embeddings",
            len(new_cache),
        )
        return len(new_cache)

    except Exception as exc:
        logger.error("refresh_embedding_cache error: %s", exc)
        return len(_cached_patients)


def match_embedding_to_patient(
    embedding: list,
    threshold: float = 0.80,
    ward_filter: Optional[str] = None,
) -> Optional[Dict]:
    """
    Compare a live face embedding against all cached patient embeddings.

    Parameters
    ----------
    embedding : list of float
        The 512-dim face embedding from the live frame.
    threshold : float
        Minimum cosine similarity to accept a match (0.80 default).
    ward_filter : str or None
        If set, only match against patients in this ward.

    Returns
    -------
    dict with keys { patient_id, name, ward, confidence, mongo_id }
    or None if no match above threshold.
    """
    global _stats

    start = time.time()

    try:
        query = np.array(embedding, dtype=np.float32)
        norm = np.linalg.norm(query)
        if norm < 1e-10:
            _stats["misses"] += 1
            return None
        query = query / norm

        best_score = -1.0
        best_patient = None

        with _cache_lock:
            patients = list(_cached_patients)  # snapshot

        if not patients:
            # Cache is empty — try a refresh
            refresh_embedding_cache(force=True)
            with _cache_lock:
                patients = list(_cached_patients)

        for patient_info in patients:
            # Optional ward filter
            if ward_filter and patient_info["ward"] != ward_filter:
                continue

            for stored_emb in patient_info["embeddings"]:
                score = float(np.dot(query, stored_emb))  # cosine sim ∈ [-1, 1]
                if score > best_score:
                    best_score = score
                    best_patient = patient_info

        elapsed_ms = (time.time() - start) * 1000
        _stats["total_matches"] += 1
        # Running average
        n = _stats["total_matches"]
        _stats["avg_match_time_ms"] = (
            (_stats["avg_match_time_ms"] * (n - 1) + elapsed_ms) / n
        )

        if best_score >= threshold and best_patient is not None:
            _stats["hits"] += 1
            logger.debug(
                "Cache match: %s (score=%.4f, threshold=%.2f, time=%.1fms)",
                best_patient["name"], best_score, threshold, elapsed_ms,
            )
            return {
                "patient_id": best_patient["patient_id"],
                "name": best_patient["name"],
                "ward": best_patient["ward"],
                "confidence": round(best_score, 4),
                "mongo_id": best_patient["mongo_id"],
            }

        _stats["misses"] += 1
        logger.debug(
            "No cache match above %.2f (best=%.4f, time=%.1fms)",
            threshold, best_score, elapsed_ms,
        )
        return None

    except Exception as exc:
        logger.error("match_embedding_to_patient error: %s", exc)
        _stats["misses"] += 1
        return None


def get_performance_stats() -> dict:
    """
    Return performance statistics for the face recognition cache.
    """
    with _cache_lock:
        return dict(_stats)
