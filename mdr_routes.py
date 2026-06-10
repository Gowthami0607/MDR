"""
routes/mdr_routes.py — MDR Risk Prediction API routes (NEW, extends existing system).
Handles: prediction trigger, dashboard stats, patient risk retrieval, risk trend.
"""

import logging
from datetime import datetime

from flask import Blueprint, jsonify, request, render_template, redirect, url_for, flash
from flask_login import current_user, login_required
from bson import ObjectId

logger = logging.getLogger(__name__)

mdr_bp = Blueprint("mdr", __name__, url_prefix="/mdr")


# ════════════════════════════════════════════════════════════════════
# REST API endpoints — JSON
# ════════════════════════════════════════════════════════════════════

@mdr_bp.route("/api/predict", methods=["POST"])
@login_required
def api_predict():
    """
    POST /mdr/api/predict
    Body: JSON with 18 MDR feature fields + patient_id
    Returns: { riskPercentage, riskLevel, reasons, finalRisk, ... }
    """
    try:
        data = request.get_json(force=True) or {}
        patient_id = data.get("patient_id", "").strip()
        if not patient_id:
            return jsonify({"error": "patient_id is required"}), 400

        from services.mdr_prediction_service import (
            predict_mdr_risk, compute_exposure_score,
            compute_final_risk, save_mdr_prediction,
        )
        from models.contact_model import Contact

        # Step 1: AI Risk Prediction
        ai_result = predict_mdr_risk(data)

        # Step 2: Exposure Score from existing contact tracing
        try:
            recent_contacts = Contact.get_recent(limit=100)
            patient_contacts = [
                c.to_dict() for c in recent_contacts
                if (c.person_a_id == patient_id or c.person_b_id == patient_id)
            ]
            # Add contact_type inferred from existing data
            for c in patient_contacts:
                if not c.get("contact_type"):
                    # Infer from distance/duration
                    dist = float(c.get("distance_meters") or 5)
                    if dist <= 1.5:
                        c["contact_type"] = "direct"
                    elif dist <= 3.0:
                        c["contact_type"] = "room"
                    else:
                        c["contact_type"] = "ward"
        except Exception:
            patient_contacts = []

        exposure_score = compute_exposure_score(patient_contacts)

        # Override if form data provided direct contact info
        if data.get("Contact_With_MDR_Patient") in (1, True, "1", "yes"):
            n = int(data.get("Number_Of_MDR_Contacts", 1))
            exposure_score = max(exposure_score, 25 + (n - 1) * 5)

        # Step 3: Final combined risk
        final = compute_final_risk(ai_result["riskPercentage"], exposure_score)

        # Merge results
        response = {
            **ai_result,
            "exposureScore": exposure_score,
            "finalRisk": final["finalRisk"],
            "finalRiskLevel": final["riskLevel"],
            "alerts": final["alerts"],
            "recommendations": final["recommendations"],
            "contactCount": len(patient_contacts),
        }

        # Step 4: Persist to DB
        save_mdr_prediction(patient_id, {
            **response,
            "riskPercentage": response["riskPercentage"],
        })

        # Step 5: Emit socket alert if high risk
        if final["finalRisk"] > 70:
            try:
                from app import socketio
                socketio.emit("new_alert", {
                    "message": f"⚠ High MDR Risk: {patient_id} ({final['finalRisk']}%)",
                    "risk_score": final["finalRisk"] / 100,
                    "risk_level": final["riskLevel"],
                    "timestamp": datetime.utcnow().isoformat(),
                })
            except Exception:
                pass

        return jsonify({"success": True, "prediction": response})

    except Exception as exc:
        logger.error("mdr/api/predict error: %s", exc)
        return jsonify({"error": str(exc)}), 500


@mdr_bp.route("/api/patient/<patient_id>/risk")
@login_required
def api_patient_risk(patient_id):
    """GET /mdr/api/patient/<id>/risk — latest MDR prediction for a patient."""
    try:
        from services.mdr_prediction_service import get_mdr_prediction
        pred = get_mdr_prediction(patient_id)
        if not pred:
            return jsonify({"found": False})
        # Serialise ObjectId
        pred["_id"] = str(pred.get("_id", ""))
        if pred.get("predicted_at"):
            pred["predicted_at"] = pred["predicted_at"].isoformat()
        return jsonify({"found": True, "prediction": pred})
    except Exception as exc:
        logger.error("api_patient_risk error: %s", exc)
        return jsonify({"error": str(exc)}), 500


@mdr_bp.route("/api/dashboard-stats")
@login_required
def api_dashboard_stats():
    """GET /mdr/api/dashboard-stats — MDR widget data for dashboard."""
    try:
        from services.mdr_prediction_service import (
            get_mdr_dashboard_stats, get_risk_trend, get_ward_mdr_distribution,
        )
        stats = get_mdr_dashboard_stats()
        trend = get_risk_trend(days=7)

        # Reshape trend for Chart.js
        dates = sorted(set(r["_id"]["date"] for r in trend))
        trend_data = {
            "labels": dates,
            "high":     [sum(r["count"] for r in trend if r["_id"]["date"] == d and r["_id"]["risk_level"] == "High")     for d in dates],
            "moderate": [sum(r["count"] for r in trend if r["_id"]["date"] == d and r["_id"]["risk_level"] == "Moderate") for d in dates],
            "low":      [sum(r["count"] for r in trend if r["_id"]["date"] == d and r["_id"]["risk_level"] == "Low")      for d in dates],
        }

        ward_dist = get_ward_mdr_distribution()
        wards = {}
        for w in ward_dist:
            ward = (w.get("_id") or {}).get("ward") or "Unknown"
            lvl  = (w.get("_id") or {}).get("risk_level") or "Unknown"
            wards.setdefault(ward, {})[lvl] = w["count"]

        return jsonify({
            "stats": stats,
            "trend": trend_data,
            "ward_distribution": wards,
        })
    except Exception as exc:
        logger.error("api_dashboard_stats error: %s", exc)
        return jsonify({"error": str(exc)}), 500


@mdr_bp.route("/api/all-predictions")
@login_required
def api_all_predictions():
    """GET all MDR predictions for table view."""
    try:
        from app import mongo
        docs = list(mongo.db.mdr_predictions.find(
            {}, sort=[("predicted_at", -1)], limit=200
        ))
        result = []
        for d in docs:
            d["_id"] = str(d["_id"])
            if d.get("predicted_at"):
                d["predicted_at"] = d["predicted_at"].isoformat()
            result.append(d)
        return jsonify({"predictions": result})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


# ════════════════════════════════════════════════════════════════════
# PAGE routes — HTML
# ════════════════════════════════════════════════════════════════════

@mdr_bp.route("/risk-dashboard")
@login_required
def risk_dashboard():
    """MDR Risk Analytics page."""
    try:
        from services.mdr_prediction_service import get_mdr_dashboard_stats
        stats = get_mdr_dashboard_stats()
        return render_template("mdr_dashboard.html", mdr_stats=stats)
    except Exception as exc:
        logger.error("risk_dashboard error: %s", exc)
        return render_template("mdr_dashboard.html", mdr_stats={})
