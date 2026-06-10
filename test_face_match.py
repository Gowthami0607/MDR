"""
Test face matching: capture a webcam frame, extract face embeddings,
and compare against all registered patients to debug why matching fails.
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

# Minimal Flask app context for Patient model
os.environ["MONGO_AUTO_START"] = "0"
from app import create_app
app = create_app()

with app.app_context():
    from models.patient_model import Patient
    from services.face_service import match_face, extract_face_from_frame, embed_roi_direct
    import numpy as np
    import cv2

    # Load registered patients
    patients = Patient.get_all_active()
    print(f"\n=== {len(patients)} registered patients ===")
    for p in patients:
        embs = p.embeddings
        if embs:
            arr = np.array(embs[0], dtype=np.float32)
            print(f"  {p.name}: {len(embs)} embeddings, norm={np.linalg.norm(arr):.4f}")

    # Capture a frame from webcam
    print("\n--- Capturing webcam frame ---")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam")
        sys.exit(1)

    ret, frame = cap.read()
    cap.release()
    if not ret:
        print("ERROR: Cannot read frame")
        sys.exit(1)

    print(f"Frame shape: {frame.shape}")

    # Method 1: extract_face_from_frame (MTCNN full pipeline)
    print("\n--- Method 1: MTCNN full pipeline (extract_face_from_frame) ---")
    embeddings_mtcnn = extract_face_from_frame(frame)
    print(f"Faces detected: {len(embeddings_mtcnn)}")

    for i, emb in enumerate(embeddings_mtcnn):
        result = match_face(emb, patients, threshold=0.50)  # Low threshold for debugging
        arr = np.array(emb, dtype=np.float32)
        print(f"\n  Face {i}: norm={np.linalg.norm(arr):.4f}")
        
        # Show scores against all patients
        for p in patients:
            for stored in p.embeddings:
                stored_arr = np.array(stored, dtype=np.float32)
                stored_arr = stored_arr / (np.linalg.norm(stored_arr) + 1e-10)
                query = arr / (np.linalg.norm(arr) + 1e-10)
                score = float(np.dot(query, stored_arr))
                print(f"    vs {p.name}: cosine_sim={score:.4f}")
        
        if result:
            print(f"  MATCH: {result['patient'].name} (conf={result['confidence']:.4f})")
        else:
            print(f"  NO MATCH above threshold")

    # Method 2: embed_roi_direct (what live stream uses)
    print("\n--- Method 2: embed_roi_direct (live stream method) ---")
    from services.detect_service import detect_persons
    
    frame_small = cv2.resize(frame, (416, 312))
    detections = detect_persons(frame_small)
    print(f"Person detections: {len(detections)}")

    for i, det in enumerate(detections):
        x1, y1, x2, y2, conf = det
        h, w = frame_small.shape[:2]
        y1c, y2c = max(0, int(y1)), min(h, int(y2))
        x1c, x2c = max(0, int(x1)), min(w, int(x2))
        roi = frame_small[y1c:y2c, x1c:x2c]
        
        emb = embed_roi_direct(roi)
        if emb is None:
            print(f"  Detection {i}: embed_roi_direct returned None")
            continue
            
        arr = np.array(emb, dtype=np.float32)
        print(f"\n  Detection {i}: bbox=({x1},{y1},{x2},{y2}), norm={np.linalg.norm(arr):.4f}")
        
        for p in patients:
            for stored in p.embeddings:
                stored_arr = np.array(stored, dtype=np.float32)
                stored_arr = stored_arr / (np.linalg.norm(stored_arr) + 1e-10)
                query = arr / (np.linalg.norm(arr) + 1e-10)
                score = float(np.dot(query, stored_arr))
                print(f"    vs {p.name}: cosine_sim={score:.4f}")
        
        result = match_face(emb, patients, threshold=0.50)
        if result:
            print(f"  MATCH: {result['patient'].name} (conf={result['confidence']:.4f})")
        else:
            print(f"  NO MATCH above threshold")

    print("\n=== DONE ===")
