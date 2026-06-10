"""
services/mdr_prediction_service.py
====================================
MDR Risk Prediction Service (NEW — integrated into existing system).
Uses Random Forest with 18 clinical features from patient registration.
Called after patient registration to produce AI risk score + explainability.
"""

import logging
import os
import json
import hashlib
from datetime import datetime
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# ── Feature columns (must match registration form) ───────────────────────────
MDR_FEATURE_COLS = [
    "Age", "Gender", "Length_of_Hospital_Stay", "ICU_Admission",
    "Previous_Hospitalization", "Previous_MDR_Infection",
    "Diabetes", "HIV_Status", "Immunocompromised",
    "Contact_With_MDR_Patient", "Number_Of_MDR_Contacts",
    "Carbapenem_Usage", "Cephalosporin_Usage", "Quinolone_Usage",
    "Antibiotic_Exposure_Days", "Multiple_Antibiotics",
    "Treatment_Adherence", "Recurrent_Infection",
]

# Feature display names for UI
MDR_FEATURE_LABELS = {
    "Age": "Patient Age",
    "Gender": "Gender",
    "Length_of_Hospital_Stay": "Hospital Stay Duration",
    "ICU_Admission": "ICU Admission",
    "Previous_Hospitalization": "Previous Hospitalization",
    "Previous_MDR_Infection": "Previous MDR Infection",
    "Diabetes": "Diabetes",
    "HIV_Status": "HIV Positive",
    "Immunocompromised": "Immunocompromised State",
    "Contact_With_MDR_Patient": "MDR Patient Contact",
    "Number_Of_MDR_Contacts": "Number of MDR Contacts",
    "Carbapenem_Usage": "Carbapenem Usage",
    "Cephalosporin_Usage": "Cephalosporin Usage",
    "Quinolone_Usage": "Quinolone Usage",
    "Antibiotic_Exposure_Days": "Antibiotic Exposure Days",
    "Multiple_Antibiotics": "Multiple Antibiotics",
    "Treatment_Adherence": "Treatment Non-Adherence",
    "Recurrent_Infection": "Recurrent Infection",
}

# ── Risk weights for explainability (evidence-based) ─────────────────────────
FEATURE_WEIGHTS = {
    "Previous_MDR_Infection": 25,
    "ICU_Admission": 18,
    "Carbapenem_Usage": 15,
    "Number_Of_MDR_Contacts": 14,
    "Contact_With_MDR_Patient": 12,
    "HIV_Status": 12,
    "Immunocompromised": 11,
    "Multiple_Antibiotics": 10,
    "Recurrent_Infection": 10,
    "Previous_Hospitalization": 9,
    "Quinolone_Usage": 8,
    "Treatment_Adherence": 8,
    "Cephalosporin_Usage": 7,
    "Diabetes": 6,
    "Length_of_Hospital_Stay": 5,
    "Antibiotic_Exposure_Days": 4,
    "Age": 3,
    "Gender": 1,
}


def risk_level_from_score(score: float) -> str:
    """Convert 0-100 score to risk level label."""
    if score <= 40:
        return "Low"
    elif score <= 70:
        return "Moderate"
    return "High"


def _build_feature_vector(patient_data: dict) -> np.ndarray:
    """Build a numpy feature vector from patient data dict."""
    vec = []
    for col in MDR_FEATURE_COLS:
        val = patient_data.get(col, 0)
        # Normalise booleans / strings to numeric
        if isinstance(val, bool):
            vec.append(1.0 if val else 0.0)
        elif isinstance(val, str):
            vec.append(1.0 if val.lower() in ("yes", "true", "1", "male") else 0.0)
        else:
            try:
                vec.append(float(val))
            except (TypeError, ValueError):
                vec.append(0.0)
    return np.array(vec, dtype=np.float32)


def _rule_based_prediction(features: dict) -> dict:
    """
    Deterministic rule-based MDR risk scoring used when ML model is unavailable.
    Returns same structure as ML prediction.
    """
    score = 0.0
    reasons = []

    binary_checks = [
        ("Previous_MDR_Infection", 25, "Previous MDR Infection"),
        ("ICU_Admission", 18, "ICU Admission"),
        ("Carbapenem_Usage", 15, "Carbapenem Usage"),
        ("Contact_With_MDR_Patient", 12, "Contact with MDR Patient"),
        ("HIV_Status", 12, "HIV Positive Status"),
        ("Immunocompromised", 11, "Immunocompromised State"),
        ("Multiple_Antibiotics", 10, "Multiple Antibiotic Regimen"),
        ("Recurrent_Infection", 10, "Recurrent Infection"),
        ("Previous_Hospitalization", 9, "Previous Hospitalization"),
        ("Quinolone_Usage", 8, "Quinolone Usage"),
        ("Treatment_Adherence", 8, "Treatment Non-Adherence"),
        ("Cephalosporin_Usage", 7, "Cephalosporin Usage"),
        ("Diabetes", 6, "Diabetes Comorbidity"),
    ]

    for key, weight, label in binary_checks:
        val = features.get(key, 0)
        is_positive = (
            val == 1 or val is True or
            (isinstance(val, str) and val.lower() in ("yes", "true", "1"))
        )
        if is_positive:
            score += weight
            reasons.append({"feature": label, "contribution": weight})

    # Continuous features
    contacts = int(features.get("Number_Of_MDR_Contacts", 0))
    if contacts > 0:
        contact_score = min(contacts * 5, 20)
        score += contact_score
        reasons.append({"feature": f"{contacts} MDR Contact(s)", "contribution": contact_score})

    ab_days = int(features.get("Antibiotic_Exposure_Days", 0))
    if ab_days > 7:
        ab_score = min(int(ab_days / 7) * 3, 12)
        score += ab_score
        reasons.append({"feature": f"Antibiotic Use ({ab_days} days)", "contribution": ab_score})

    age = int(features.get("Age", 0))
    if age > 65:
        score += 5
        reasons.append({"feature": "Age > 65", "contribution": 5})
    elif age < 5:
        score += 4
        reasons.append({"feature": "Age < 5 (Infant)", "contribution": 4})

    stay = int(features.get("Length_of_Hospital_Stay", 0))
    if stay > 14:
        score += 5
        reasons.append({"feature": f"Hospital Stay ({stay} days)", "contribution": 5})

    # Cap at 100
    score = min(float(score), 100.0)
    reasons.sort(key=lambda x: x["contribution"], reverse=True)

    return {
        "riskPercentage": round(score, 1),
        "riskLevel": risk_level_from_score(score),
        "reasons": reasons[:8],  # top 8 contributors
        "modelUsed": "Rule-Based (ML model unavailable)",
    }


def predict_mdr_risk(patient_data: dict) -> dict:
    """
    Predict MDR risk for a patient.
    Priority: 1) MDRPredictor (XGBoost/RF from files.zip) → 2) RF fallback → 3) Rule-based.

    Parameters
    ----------
    patient_data : dict  — contains all 18 MDR feature fields + patient info

    Returns
    -------
    {
        riskPercentage: float,
        riskLevel: str,          # Low / Moderate / High
        reasons: list[dict],
        modelUsed: str,
        featureContributions: dict,
    }
    """
    # ── PRIORITY 1: Use advanced MDRPredictor (XGBoost winner from files.zip) ──
    try:
        model_dir = os.path.join(os.path.dirname(__file__), "..", "mdr_model")
        predictor_path = os.path.join(model_dir, "mdr_predictor.py")
        xgb_path = os.path.join(model_dir, "xgb_model.joblib")
        rf_path  = os.path.join(model_dir, "rf_model.joblib")
        le_path  = os.path.join(model_dir, "label_encoders.joblib")

        if os.path.exists(xgb_path) and os.path.exists(le_path):
            import sys
            sys.path.insert(0, model_dir)
            from mdr_predictor import MDRPredictor
            predictor = MDRPredictor(model_dir=model_dir, preferred_model="xgboost")

            # Map service fields to MDRPredictor schema (best-effort)
            mapped = {
                "Patient_ID": patient_data.get("patient_id", "UNKNOWN"),
                "Age": int(patient_data.get("Age", 40)),
                "Gender": "Male" if int(patient_data.get("Gender", 0)) == 1 else "Female",
                "Length_of_Hospital_Stay": int(patient_data.get("Length_of_Hospital_Stay", 0)),
                "ICU_Admission": int(patient_data.get("ICU_Admission", 0)),
                "Previous_Hospitalization": int(patient_data.get("Previous_Hospitalization", 0)),
                "Previous_MDR_Infection": int(patient_data.get("Previous_MDR_Infection", 0)),
                "Antibiotic_Use_Last_90_Days": int(patient_data.get("Multiple_Antibiotics", 0)),
                "Number_of_Antibiotics_Used": int(patient_data.get("Number_Of_MDR_Contacts", 0)),
                "Duration_of_Antibiotic_Use": int(patient_data.get("Antibiotic_Exposure_Days", 0)),
                "Recent_Surgery": 0,
                "Chronic_Disease": int(patient_data.get("Diabetes", 0)),
                "Diabetes": int(patient_data.get("Diabetes", 0)),
                "Kidney_Disease": 0,
                "Immunocompromised": int(patient_data.get("Immunocompromised", 0)),
                "Mechanical_Ventilation": int(patient_data.get("ICU_Admission", 0)),
                "Catheter_Use": 0,
                "Infection_Type": "Pneumonia",
                "Pathogen_Type": "MRSA",
                "White_Blood_Cell_Count": 10000,
                "C_Reactive_Protein": 50,
                "Fever": 0,
                "Culture_Test_Positive": int(patient_data.get("Recurrent_Infection", 0)),
                "Prior_Antibiotic_Failure": int(patient_data.get("Treatment_Adherence", 0)),
                "Ward_Type": "ICU" if int(patient_data.get("ICU_Admission", 0)) else "General",
                "Contact_With_MDR_Patient": int(patient_data.get("Contact_With_MDR_Patient", 0)),
            }

            result = predictor.predict(mapped)
            reasons = [
                {"feature": f["feature"], "contribution": round(f["importance"] * 100, 1)}
                for f in result.top_risk_factors
            ]
            return {
                "riskPercentage": result.risk_score_pct,
                "riskLevel": result.risk_classification,
                "reasons": reasons,
                "modelUsed": f"XGBoost Classifier (AUC: {predictor.metrics.get('xgboost', {}).get('cv_auc_mean', 0):.3f})",
                "featureContributions": {r["feature"]: r["contribution"] for r in reasons},
                "isolation_recommended": result.isolation_recommended,
                "culture_test_recommended": result.culture_test_recommended,
                "clinical_suggestions": result.clinical_suggestions,
                "alert_level": result.alert_level,
            }
    except Exception as exc:
        logger.warning("MDRPredictor (XGBoost) unavailable (%s), trying RF fallback.", exc)

    # ── PRIORITY 2: RF model (rf_mdr_model.joblib) ─────────────────────────────
    try:
        model_path = os.path.join(
            os.path.dirname(__file__), "..", "mdr_model", "rf_mdr_model.joblib"
        )
        if os.path.exists(model_path):
            import joblib
            model = joblib.load(model_path)
            vec = _build_feature_vector(patient_data).reshape(1, -1)
            prob = float(model.predict_proba(vec)[0][1])
            score = round(prob * 100, 1)
            reasons = _compute_feature_contributions(patient_data, model)
            return {
                "riskPercentage": score,
                "riskLevel": risk_level_from_score(score),
                "reasons": reasons,
                "modelUsed": "Random Forest Classifier",
                "featureContributions": {r["feature"]: r["contribution"] for r in reasons},
            }
    except Exception as exc:
        logger.warning("RF model unavailable (%s), using rule-based fallback.", exc)

    # ── PRIORITY 3: Rule-based fallback ────────────────────────────────────────
    result = _rule_based_prediction(patient_data)
    result["featureContributions"] = {r["feature"]: r["contribution"] for r in result["reasons"]}
    return result


def _compute_feature_contributions(patient_data: dict, model) -> list:
    """Compute feature contributions using model feature importances."""
    try:
        importances = model.feature_importances_
        contributions = []
        for i, col in enumerate(MDR_FEATURE_COLS):
            val = patient_data.get(col, 0)
            is_active = False
            if isinstance(val, bool):
                is_active = val
            elif isinstance(val, str):
                is_active = val.lower() in ("yes", "true", "1")
            elif isinstance(val, (int, float)):
                is_active = val > 0

            if is_active:
                contrib = round(float(importances[i]) * 100, 1)
                if contrib > 0.5:
                    contributions.append({
                        "feature": MDR_FEATURE_LABELS.get(col, col),
                        "contribution": contrib,
                    })

        contributions.sort(key=lambda x: x["contribution"], reverse=True)
        return contributions[:8]
    except Exception:
        return _rule_based_prediction(patient_data)["reasons"]


def compute_exposure_score(contacts: list) -> float:
    """
    Compute exposure score from contact tracing data.

    contacts: list of contact event dicts with keys:
        contact_type: "direct" | "room" | "ward"
        is_mdr: bool
    """
    score = 0.0
    mdr_contacts = [c for c in contacts if c.get("is_mdr") or c.get("person_b_is_mdr")]

    for c in mdr_contacts:
        ctype = c.get("contact_type", "").lower()
        if ctype == "direct":
            score += 25
        elif ctype == "room":
            score += 15
        elif ctype == "ward":
            score += 10

    # Multiple contacts bonus
    if len(mdr_contacts) > 1:
        score += (len(mdr_contacts) - 1) * 5

    return min(float(score), 100.0)


def compute_final_risk(ai_risk_pct: float, exposure_score: float) -> dict:
    """
    Combine AI risk and exposure score into final MDR risk.
    Formula: FinalRisk = (AI_Risk × 0.8) + (ExposureScore × 0.2)
    """
    final = (ai_risk_pct * 0.8) + (exposure_score * 0.2)
    final = round(min(final, 100.0), 1)
    level = risk_level_from_score(final)

    # Alerts
    alerts = []
    recommendations = []

    if final > 90:
        alerts.append({
            "type": "critical",
            "icon": "🚨",
            "message": "Critical MDR Risk",
        })
        recommendations = [
            "Immediate Isolation Required",
            "Infectious Disease Specialist Review",
            "Priority Culture Testing",
            "Notify Infection Control Team",
        ]
    elif final > 70:
        alerts.append({
            "type": "high",
            "icon": "⚠️",
            "message": "High MDR Risk",
        })
        recommendations = [
            "Isolation Recommended",
            "Laboratory Culture Test Recommended",
            "Close Monitoring Required",
            "Enhanced Hand Hygiene Protocol",
        ]
    elif final > 40:
        alerts.append({
            "type": "moderate",
            "icon": "🔶",
            "message": "Moderate MDR Risk",
        })
        recommendations = [
            "Enhanced Monitoring",
            "Antibiotic Stewardship Review",
            "Regular Risk Reassessment",
        ]
    else:
        recommendations = [
            "Routine Precautions",
            "Standard Monitoring",
            "Reassess if clinical status changes",
        ]

    return {
        "finalRisk": final,
        "riskLevel": level,
        "aiRisk": ai_risk_pct,
        "exposureScore": exposure_score,
        "alerts": alerts,
        "recommendations": recommendations,
    }


def save_mdr_prediction(patient_id: str, result: dict) -> bool:
    """Persist prediction results to MongoDB mdr_predictions collection."""
    try:
        from app import mongo
        doc = {
            "patient_id": patient_id,
            "ai_risk_pct": result.get("riskPercentage", 0),
            "risk_level": result.get("riskLevel", "Unknown"),
            "reasons": result.get("reasons", []),
            "feature_contributions": result.get("featureContributions", {}),
            "model_used": result.get("modelUsed", "Unknown"),
            "predicted_at": datetime.utcnow(),
        }
        mongo.db.mdr_predictions.update_one(
            {"patient_id": patient_id},
            {"$set": doc},
            upsert=True,
        )
        logger.info("MDR prediction saved for patient %s", patient_id)
        return True
    except Exception as exc:
        logger.error("save_mdr_prediction error: %s", exc)
        return False


def get_mdr_prediction(patient_id: str) -> Optional[dict]:
    """Retrieve latest MDR prediction for a patient."""
    try:
        from app import mongo
        doc = mongo.db.mdr_predictions.find_one(
            {"patient_id": patient_id},
            sort=[("predicted_at", -1)],
        )
        return doc
    except Exception as exc:
        logger.error("get_mdr_prediction error: %s", exc)
        return None


def get_mdr_dashboard_stats() -> dict:
    """Aggregate MDR prediction stats for dashboard widgets."""
    try:
        from app import mongo
        pipeline = [
            {"$group": {
                "_id": "$risk_level",
                "count": {"$sum": 1},
            }}
        ]
        results = list(mongo.db.mdr_predictions.aggregate(pipeline))
        counts = {"Low": 0, "Moderate": 0, "High": 0}
        for r in results:
            lvl = r.get("_id", "")
            if lvl in counts:
                counts[lvl] = r["count"]

        total = sum(counts.values())
        active_alerts = counts.get("High", 0)

        return {
            "total_predictions": total,
            "high_risk": counts["High"],
            "moderate_risk": counts["Moderate"],
            "low_risk": counts["Low"],
            "active_alerts": active_alerts,
        }
    except Exception as exc:
        logger.error("get_mdr_dashboard_stats error: %s", exc)
        return {"total_predictions": 0, "high_risk": 0, "moderate_risk": 0, "low_risk": 0, "active_alerts": 0}


def get_ward_mdr_distribution() -> list:
    """Get MDR risk distribution per ward for dashboard chart."""
    try:
        from app import mongo
        pipeline = [
            {"$lookup": {
                "from": "patients",
                "localField": "patient_id",
                "foreignField": "patient_id",
                "as": "patient_info",
            }},
            {"$unwind": {"path": "$patient_info", "preserveNullAndEmptyArrays": True}},
            {"$group": {
                "_id": {
                    "ward": "$patient_info.ward",
                    "risk_level": "$risk_level",
                },
                "count": {"$sum": 1},
            }},
        ]
        return list(mongo.db.mdr_predictions.aggregate(pipeline))
    except Exception:
        return []


def get_risk_trend(days: int = 7) -> list:
    """Get daily MDR risk trend for the last N days."""
    try:
        from app import mongo
        from datetime import timedelta
        start = datetime.utcnow() - timedelta(days=days)
        pipeline = [
            {"$match": {"predicted_at": {"$gte": start}}},
            {"$group": {
                "_id": {
                    "date": {"$dateToString": {"format": "%Y-%m-%d", "date": "$predicted_at"}},
                    "risk_level": "$risk_level",
                },
                "count": {"$sum": 1},
            }},
            {"$sort": {"_id.date": 1}},
        ]
        return list(mongo.db.mdr_predictions.aggregate(pipeline))
    except Exception:
        return []
