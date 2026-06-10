#!/usr/bin/env python
"""
status_check.py — Verify which components are actually functional.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

def check_dependencies():
    """Check if critical dependencies are installed."""
    print("\n" + "="*60)
    print("DEPENDENCY CHECK")
    print("="*60)
    
    deps = {
        "flask": "Web framework",
        "pymongo": "Database connection",
        "flask_login": "User authentication",
        "flask_socketio": "Real-time updates",
        "PIL": "Image processing",
        "numpy": "Numerical computing",
        "torch": "PyTorch (face detection)",
        "facenet_pytorch": "Face recognition",
        "ultralytics": "YOLO object detection",
        "sklearn": "ML model training",
        "shap": "Model explainability",
    }
    
    for module, desc in deps.items():
        try:
            __import__(module)
            print(f"✓ {module:20} - {desc}")
        except ImportError:
            print(f"✗ {module:20} - {desc} [MISSING]")

def check_database():
    """Check MongoDB connection."""
    print("\n" + "="*60)
    print("DATABASE CHECK")
    print("="*60)
    
    try:
        from app import create_app
        app = create_app()
        with app.app_context():
            from pymongo import MongoClient
            from config import get_config
            cfg = get_config()
            client = MongoClient(cfg.MONGO_URI, serverSelectionTimeoutMS=5000)
            client.server_info()
            
            # Check collections
            db = client.mdr_ai_system
            collections = db.list_collection_names()
            print(f"✓ MongoDB connected at: {cfg.MONGO_URI}")
            print(f"✓ Collections: {', '.join(collections) if collections else 'None yet'}")
            
            # Check users
            user_count = db.users.count_documents({})
            print(f"✓ Users in database: {user_count}")
            
            users = db.users.find({}, {"email": 1, "role": 1})
            for user in users:
                print(f"  - {user.get('email')} ({user.get('role')})")
    except Exception as e:
        print(f"✗ MongoDB connection failed: {e}")

def check_models():
    """Check ML models availability."""
    print("\n" + "="*60)
    print("ML MODELS CHECK")
    print("="*60)
    
    try:
        from app import create_app
        app = create_app()
        with app.app_context():
            # Check if model files exist
            from config import get_config
            cfg = get_config()
            
            print(f"Model directory: {cfg.MODEL_DIR}")
            if os.path.exists(cfg.MODEL_DIR):
                print(f"✓ Model directory exists")
                models = os.listdir(cfg.MODEL_DIR)
                if models:
                    print(f"  Files: {', '.join(models)}")
                else:
                    print(f"  (directory is empty)")
            else:
                print(f"✗ Model directory not found")
            
            # Try to import services
            print("\nServices:")
            try:
                from services.detect_service import detect_persons
                print(f"✓ Person detection service (YOLO) - available")
            except Exception as e:
                print(f"✗ Person detection service - {e}")
            
            try:
                from services.face_service import generate_embedding
                print(f"✓ Face recognition service (FaceNet) - available")
            except Exception as e:
                print(f"✗ Face recognition service - {e}")
            
            try:
                from services.risk_service import predict_risk
                print(f"✓ Risk prediction service - available")
            except Exception as e:
                print(f"✗ Risk prediction service - {e}")
    except Exception as e:
        print(f"✗ Error checking models: {e}")

def check_api_endpoints():
    """Check if API endpoints are accessible."""
    print("\n" + "="*60)
    print("API ENDPOINTS CHECK")
    print("="*60)
    
    try:
        from app import create_app
        app = create_app()
        
        routes = []
        for rule in app.url_map.iter_rules():
            if 'static' not in rule.endpoint:
                routes.append({
                    'endpoint': rule.endpoint,
                    'path': str(rule),
                    'methods': ', '.join(rule.methods - {'OPTIONS', 'HEAD'})
                })
        
        print(f"Total endpoints registered: {len(routes)}\n")
        
        # Group by prefix
        prefixes = {}
        for route in routes:
            prefix = route['path'].split('/')[1] if '/' in route['path'] else 'root'
            if prefix not in prefixes:
                prefixes[prefix] = []
            prefixes[prefix].append(route)
        
        for prefix in sorted(prefixes.keys()):
            print(f"\n{prefix.upper()}:")
            for route in prefixes[prefix]:
                print(f"  {route['methods']:10} {route['path']}")
    except Exception as e:
        print(f"✗ Error checking endpoints: {e}")

def check_frontend_files():
    """Check if frontend files exist."""
    print("\n" + "="*60)
    print("FRONTEND FILES CHECK")
    print("="*60)
    
    frontend_dir = os.path.join(os.path.dirname(__file__), "..", "..", "mdr_frontend", "mdr_frontend")
    
    required_files = {
        "templates/base.html": "Base template",
        "templates/login.html": "Login page",
        "templates/dashboard.html": "Dashboard",
        "templates/admin.html": "Admin panel",
        "static/css/style.css": "Stylesheet",
        "static/js/dashboard.js": "Dashboard JS",
    }
    
    print(f"Frontend path: {frontend_dir}\n")
    
    for file, desc in required_files.items():
        file_path = os.path.join(frontend_dir, file)
        if os.path.exists(file_path):
            size = os.path.getsize(file_path)
            print(f"✓ {file:30} ({size:,} bytes) - {desc}")
        else:
            print(f"✗ {file:30} - {desc} [NOT FOUND]")

if __name__ == "__main__":
    print("\n")
    print("╔" + "="*58 + "╗")
    print("║" + " "*14 + "MDR AI SYSTEM - FUNCTIONALITY CHECK" + " "*10 + "║")
    print("╚" + "="*58 + "╝")
    
    try:
        check_dependencies()
        check_frontend_files()
        check_database()
        check_models()
        check_api_endpoints()
        
        print("\n" + "="*60)
        print("✓ System Status Report Complete")
        print("="*60 + "\n")
    except Exception as e:
        print(f"\n✗ Fatal error: {e}\n")
        sys.exit(1)
