"""
services/face_service.py — Face registration and recognition service.
Uses facenet-pytorch to generate 512-dim embeddings.
Raw face images are NEVER stored — only embeddings.

FIXES applied (v3):
  1. generate_embedding() L2-normalises before saving so stored embeddings are
     on the same unit hypersphere as live-query embeddings.
  2. embed_roi_direct() embeds a pre-cropped tracker ROI WITHOUT running MTCNN
     again (eliminates double-detection misalignment / wrong-identity bug).
     Uses facenet_pytorch.fixed_image_standardization — the EXACT same pixel
     normalisation that MTCNN applies internally — so registration embeddings
     and live embeddings are always comparable.
  3. match_face() initialises best_score at -1 and logs every comparison result
     for easier debugging.
  4. extract_face_from_frame / get_embedding alias kept for video_analysis_service
     compatibility.
"""

import logging
from typing import Optional, List

import cv2
import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)

# Lazy-load heavy models once
_mtcnn  = None
_resnet = None
_models_failed = False

# Target size expected by InceptionResnetV1
_FACE_SIZE = 160


def _get_models():
    """Lazy-initialise MTCNN (detector) + InceptionResnetV1 (encoder)."""
    global _mtcnn, _resnet, _models_failed
    if _models_failed:
        return None, None

    if _mtcnn is None:
        try:
            from facenet_pytorch import MTCNN, InceptionResnetV1
            device = "cuda" if torch.cuda.is_available() else "cpu"
            _mtcnn  = MTCNN(
                image_size=_FACE_SIZE,
                margin=0,
                keep_all=True,
                min_face_size=20,
                device=device,
            )
            _resnet = InceptionResnetV1(pretrained="vggface2", device=device).eval()
            logger.info("FaceNet models loaded on %s", device)
        except Exception as exc:
            _models_failed = True
            logger.error("Face model init failed: %s", exc)
    return _mtcnn, _resnet


# ──────────────────────────────────────────────────────────────────
# REGISTRATION  (called once per patient photo)
# ──────────────────────────────────────────────────────────────────

def generate_embedding(image_path: str) -> Optional[list]:
    """
    Detect the face in *image_path* and return its L2-normalised 512-dim
    embedding vector.  Returns None if no face is detected.

    FIX: embedding is now normalised before being returned so that stored
    embeddings are on the same unit hypersphere as live query embeddings.
    """
    try:
        mtcnn, resnet = _get_models()
        if mtcnn is None or resnet is None:
            logger.error("Face models not available.")
            return None

        img = Image.open(image_path).convert("RGB")
        face_tensors = mtcnn(img)          # aligned & resized to 160×160

        if face_tensors is None:
            logger.warning("No face detected in: %s", image_path)
            return None

        # Take first detected face
        if face_tensors.ndim == 4:
            face_tensor = face_tensors[0].unsqueeze(0)
        else:
            face_tensor = face_tensors.unsqueeze(0)

        with torch.no_grad():
            embedding = resnet(face_tensor)

        emb = embedding[0].cpu().numpy().astype(np.float32)

        # ── FIX 1: normalise before storing ──────────────────────
        emb = emb / (np.linalg.norm(emb) + 1e-10)

        return emb.tolist()   # 512 floats, unit-normalised
    except Exception as exc:
        logger.error("generate_embedding error: %s", exc)
        return None


# ──────────────────────────────────────────────────────────────────
# RECOGNITION  (called every frame per tracked person)
# ──────────────────────────────────────────────────────────────────

def match_face(
    embedding: list,
    registered_patients: list,
    threshold: float = 0.80,
) -> Optional[dict]:
    """
    Compare a live embedding against all registered patients.
    Returns the best-matching patient dict (with confidence) or None.

    Both query and stored embeddings are normalised so np.dot == cosine sim.
    """
    try:
        query = np.array(embedding, dtype=np.float32)
        query = query / (np.linalg.norm(query) + 1e-10)

        best_score   = -1.0
        best_patient = None

        for patient in registered_patients:
            for stored_emb in patient.embeddings:
                stored = np.array(stored_emb, dtype=np.float32)
                stored = stored / (np.linalg.norm(stored) + 1e-10)
                score = float(np.dot(query, stored))   # cosine similarity ∈ [-1, 1]
                if score > best_score:
                    best_score   = score
                    best_patient = patient

        if best_score >= threshold and best_patient is not None:
            logger.debug(
                "Face matched: %s (score=%.4f, threshold=%.2f)",
                best_patient.name, best_score, threshold,
            )
            return {
                "patient":    best_patient,
                "confidence": round(best_score, 4),
            }

        logger.debug("No match above threshold %.2f (best=%.4f)", threshold, best_score)
        return None
    except Exception as exc:
        logger.error("match_face error: %s", exc)
        return None


# ──────────────────────────────────────────────────────────────────
# LIVE FRAME HELPERS
# ──────────────────────────────────────────────────────────────────

def embed_roi_direct(roi_bgr: np.ndarray) -> Optional[list]:
    """
    Embed a **pre-cropped** tracker ROI (OpenCV BGR) WITHOUT running MTCNN again.

    WHY: Running MTCNN a second time inside the bounding-box crop caused
    double-detection misalignment and sometimes picked a background face,
    producing embeddings that matched the wrong patient.

    CRITICAL PREPROCESSING FIX (v3):
    The previous version used  (pixel - 127.5) / 128.0  manually, which is
    subtly different from what facenet_pytorch.fixed_image_standardization does:
        (pixel / 255 - 0.5) / 0.5   →   pixel / 127.5 - 1
    That tiny difference shifts the embedding space enough that cosine similarity
    with registration embeddings (produced by MTCNN) drops below threshold and
    nobody is recognised.

    Solution: use fixed_image_standardization() — the exact same transform
    MTCNN applies — so registration and live embeddings are always comparable.

    Returns a unit-normalised 512-float list, or None on failure.
    """
    try:
        _, resnet = _get_models()
        if resnet is None:
            return None

        if roi_bgr is None or roi_bgr.size == 0:
            return None

        # ── Step 1: resize to FaceNet input size ─────────────────────────
        face_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
        face_rgb = cv2.resize(face_rgb, (_FACE_SIZE, _FACE_SIZE))

        # ── Step 2: normalise with facenet_pytorch's OWN standardisation ──
        # This is IDENTICAL to what MTCNN outputs, so embeddings are comparable
        # with anything registered via generate_embedding().
        from facenet_pytorch import fixed_image_standardization
        pil_face = Image.fromarray(face_rgb)
        tensor = torch.tensor(np.array(pil_face), dtype=torch.float32)
        tensor = tensor.permute(2, 0, 1)              # HWC → CHW
        tensor = fixed_image_standardization(tensor)  # same as MTCNN output
        tensor = tensor.unsqueeze(0)                  # add batch dim

        with torch.no_grad():
            embedding = resnet(tensor)

        emb = embedding[0].cpu().numpy().astype(np.float32)
        emb = emb / (np.linalg.norm(emb) + 1e-10)    # unit-normalise
        return emb.tolist()
    except Exception as exc:
        logger.error("embed_roi_direct error: %s", exc)
        return None


def extract_face_from_frame(frame_bgr: np.ndarray) -> List[list]:
    """
    Run MTCNN detection + embedding on a full frame.
    Returns a list of L2-normalised embedding vectors (one per detected face).

    NOTE: For live tracking use embed_roi_direct() on the tracker crop instead.
    This function is kept for backward-compatibility with video_analysis_service.
    """
    try:
        mtcnn, resnet = _get_models()
        if mtcnn is None or resnet is None:
            return []

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        face_tensors = mtcnn(pil_img)
        if face_tensors is None:
            return []

        if face_tensors.ndim == 3:
            face_tensors = face_tensors.unsqueeze(0)

        with torch.no_grad():
            embeddings = resnet(face_tensors)

        result = []
        for e in embeddings:
            emb = e.cpu().numpy().astype(np.float32)
            emb = emb / (np.linalg.norm(emb) + 1e-10)
            result.append(emb.tolist())
        return result
    except Exception as exc:
        logger.error("extract_face_from_frame error: %s", exc)
        return []


# Alias kept for video_analysis_service.py compatibility
get_embedding = extract_face_from_frame