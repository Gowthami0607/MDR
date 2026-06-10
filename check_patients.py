"""Check patient embeddings in MongoDB."""
from pymongo import MongoClient

c = MongoClient("mongodb://localhost:27017")
db = c["mdr_ai_system"]

patients = list(db.patients.find({"is_active": True}))
print(f"\n=== {len(patients)} active patients ===\n")

for p in patients:
    embs = p.get("embeddings", [])
    emb_lens = [len(e) for e in embs] if embs else []
    print(f"  Name: {p.get('name')}")
    print(f"  patient_id: {p.get('patient_id')}")
    print(f"  ward: {p.get('ward')}")
    print(f"  photo_file_id: {p.get('photo_file_id')}")
    print(f"  embeddings count: {len(embs)}")
    print(f"  embedding dims: {emb_lens}")
    print()

c.close()
