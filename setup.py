#!/usr/bin/env python
"""
setup.py — Initialize the MDR AI System with a test admin user.
Run this once to set up the application.
"""

import os
import sys

# Add the app directory to path
sys.path.insert(0, os.path.dirname(__file__))

from app import create_app
from models.user_model import User

def init_db():
    """Initialize database with a test admin user."""
    app = create_app()
    
    with app.app_context():
        # Check if admin user already exists
        admin = User.get_by_email("admin@hospital.com")
        
        if admin:
            print("✓ Admin user already exists: admin@hospital.com")
        else:
            # Create admin user
            admin = User.create(
                full_name="System Administrator",
                email="admin@hospital.com",
                password="Admin@123456",
                role="admin"
            )
            if admin:
                print("✓ Admin user created successfully!")
                print("  Email: admin@hospital.com")
                print("  Password: Admin@123456")
                print("  Role: admin")
            else:
                print("✗ Failed to create admin user")
                return False
        
        # Create a test doctor user
        doctor = User.get_by_email("doctor@hospital.com")
        
        if doctor:
            print("✓ Doctor user already exists: doctor@hospital.com")
        else:
            doctor = User.create(
                full_name="Dr. John Smith",
                email="doctor@hospital.com",
                password="Doctor@123456",
                role="doctor"
            )
            if doctor:
                print("✓ Doctor user created successfully!")
                print("  Email: doctor@hospital.com")
                print("  Password: Doctor@123456")
                print("  Role: doctor")
            else:
                print("✗ Failed to create doctor user")
                return False
        
        print("\n✓ Database initialization complete!")
        print("\nYou can now login at http://localhost:5000 with:")
        print("  - Admin: admin@hospital.com / Admin@123456")
        print("  - Doctor: doctor@hospital.com / Doctor@123456")
        
        return True

if __name__ == "__main__":
    try:
        success = init_db()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"✗ Error: {e}")
        sys.exit(1)
