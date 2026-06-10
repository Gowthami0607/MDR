"""
models/ml_model.py — Machine learning risk prediction model wrapper.
Automatically uses XGBoost if installed, otherwise Random Forest.
Handles training, prediction, SHAP explanations, and model persistence.
"""

import logging
import os
from datetime import datetime
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
)
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

# ── Feature columns (must match risk_service.py) ─────────────────────────────
FEATURE_COLS = [
    "contact_duration_seconds",
    "distance_meters",
    "mask_status",
    "zone_multiplier",
    "mdr_patient_present",
    "repeated_contact_count",
    "same_room_duration",
    "ventilation_score",
]

# ── Risk level mapping ────────────────────────────────────────────────────────
def score_to_level(score: float) -> str:
    if score <= 0.30:
        return "Low"
    elif score <= 0.60:
        return "Medium"
    elif score <= 0.80:
        return "High"
    return "Critical"


class RiskMLModel:
    """
    Wrapper around the chosen classifier.
    Exposes train(), predict(), explain(), save(), and load().
    """

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self.model = None
        self.scaler = StandardScaler()
        self.model_type = "RandomForest"
        self.metrics: dict = {}
        self._explainer = None

    # ── Build a fresh model instance ─────────────────────────────────────────
    def _build_model(self):
        """Return XGBoost if available, else Random Forest."""
        try:
            from xgboost import XGBClassifier
            logger.info("XGBoost available — using XGBClassifier")
            self.model_type = "XGBoost"
            return XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                use_label_encoder=False,
                eval_metric="logloss",
            )
        except ImportError:
            logger.info("XGBoost not found — using RandomForestClassifier")
            self.model_type = "RandomForest"
            return RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                class_weight="balanced",
            )

    # ── Synthetic training data (bootstraps the system on first run) ──────────
    def _generate_synthetic_data(self, n_samples: int = 1000) -> pd.DataFrame:
        """
        Generate a plausible synthetic dataset so the model can be trained
        on first launch before real data accumulates.
        Balanced classes using a mixture of high-risk and low-risk distributions.
        """
        rng = np.random.default_rng(42)
        
        # High Risk Profiles (40%)
        n_high = int(n_samples * 0.4)
        high_risk_data = {
            "contact_duration_seconds": rng.uniform(300, 1800, n_high),
            "distance_meters":          rng.uniform(0.1, 1.5, n_high),
            "mask_status":              rng.choice([0, 1], n_high, p=[0.8, 0.2]),
            "zone_multiplier":          rng.choice([2.0, 2.5], n_high),
            "mdr_patient_present":      rng.choice([1, 1], n_high), # Always present for high risk
            "repeated_contact_count":   rng.integers(3, 15, n_high),
            "same_room_duration":       rng.uniform(600, 3600, n_high),
            "ventilation_score":        rng.uniform(0.0, 0.5, n_high),
            "label":                    np.ones(n_high, dtype=int)
        }
        
        # Low Risk Profiles (60%)
        n_low = n_samples - n_high
        low_risk_data = {
            "contact_duration_seconds": rng.uniform(5, 300, n_low),
            "distance_meters":          rng.uniform(1.5, 5.0, n_low),
            "mask_status":              rng.choice([0, 1], n_low, p=[0.2, 0.8]),
            "zone_multiplier":          rng.choice([1.0, 1.5], n_low),
            "mdr_patient_present":      rng.choice([0, 1], n_low, p=[0.9, 0.1]),
            "repeated_contact_count":   rng.integers(0, 3, n_low),
            "same_room_duration":       rng.uniform(0, 600, n_low),
            "ventilation_score":        rng.uniform(0.5, 1.0, n_low),
            "label":                    np.zeros(n_low, dtype=int)
        }
        
        df_high = pd.DataFrame(high_risk_data)
        df_low = pd.DataFrame(low_risk_data)
        df = pd.concat([df_high, df_low]).sample(frac=1, random_state=42).reset_index(drop=True)
        return df

    # ── Train ─────────────────────────────────────────────────────────────────
    def train(self, df: Optional[pd.DataFrame] = None) -> dict:
        """
        Train the model with Hyperparameter Tuning and Cross-Validation.
        Returns a metrics dict.
        """
        try:
            data_source = "real_contacts"
            if df is None or len(df) < 50:
                logger.info("Using synthetic data for initial training.")
                df = self._generate_synthetic_data(1000)
                data_source = "synthetic"

            X = df[FEATURE_COLS].values
            y = df["label"].values

            # Stratified split to maintain class distribution
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y if len(np.unique(y)) > 1 else None
            )

            # Scale features
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled  = self.scaler.transform(X_test)

            # Hyperparameter space
            base_model = self._build_model()
            
            if self.model_type == "XGBoost":
                param_dist = {
                    'n_estimators': [100, 200, 300],
                    'max_depth': [4, 6, 8],
                    'learning_rate': [0.01, 0.05, 0.1],
                    'subsample': [0.8, 1.0],
                    'colsample_bytree': [0.8, 1.0]
                }
            else:
                param_dist = {
                    'n_estimators': [100, 200, 300],
                    'max_depth': [5, 10, None],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4]
                }

            # Use StratifiedKFold for cross-validation
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            
            # Use RandomizedSearchCV for faster tuning
            search = RandomizedSearchCV(
                base_model, param_distributions=param_dist,
                n_iter=10, scoring='roc_auc', cv=cv, random_state=42, n_jobs=-1
            )
            
            search.fit(X_train_scaled, y_train)
            self.model = search.best_estimator_

            # Evaluate
            y_pred  = self.model.predict(X_test_scaled)
            y_proba = self.model.predict_proba(X_test_scaled)[:, 1]

            self.metrics = {
                "model_type": self.model_type,
                "accuracy":   round(accuracy_score(y_test, y_pred), 4),
                "precision":  round(precision_score(y_test, y_pred, zero_division=0), 4),
                "recall":     round(recall_score(y_test, y_pred, zero_division=0), 4),
                "f1_score":   round(f1_score(y_test, y_pred, zero_division=0), 4),
                "roc_auc":    round(roc_auc_score(y_test, y_proba), 4) if len(np.unique(y_test)) > 1 else 0.0,
                "trained_at": datetime.utcnow().isoformat(),
                "n_samples":  len(df),
                "training_source": data_source,
                "positive_rate": round(float(np.mean(y)), 4),
                "best_params": search.best_params_
            }

            # Build SHAP explainer
            self._explainer = shap.TreeExplainer(self.model)

            self.save()
            logger.info("Model trained: %s | AUC=%.4f | Params: %s", self.model_type, self.metrics["roc_auc"], search.best_params_)
            return self.metrics
        except Exception as exc:
            logger.error("train() error: %s", exc)
            return {}

    # ── Predict ───────────────────────────────────────────────────────────────
    def predict(self, features: dict) -> dict:
        """
        Predict risk for a single contact event.
        features: dict with keys matching FEATURE_COLS.
        Returns {"risk_score": float, "risk_level": str, "shap_reasons": list}
        """
        try:
            if self.model is None:
                self.load()

            row = np.array([[features.get(c, 0) for c in FEATURE_COLS]])
            row_scaled = self.scaler.transform(row)

            risk_score = float(self.model.predict_proba(row_scaled)[0][1])
            risk_level = score_to_level(risk_score)
            reasons    = self.explain(row_scaled)

            return {
                "risk_score": round(risk_score, 4),
                "risk_level": risk_level,
                "shap_reasons": reasons,
            }
        except Exception as exc:
            logger.error("predict() error: %s", exc)
            return {"risk_score": 0.0, "risk_level": "Low", "shap_reasons": []}

    # ── SHAP Explain ──────────────────────────────────────────────────────────
    def explain(self, row_scaled: np.ndarray) -> list:
        """Return top SHAP reasons as human-readable strings."""
        try:
            if self._explainer is None:
                return []
            shap_vals = self._explainer.shap_values(row_scaled)
            # For binary classifiers shap_values returns list [neg, pos]
            vals = shap_vals[1][0] if isinstance(shap_vals, list) else shap_vals[0]
            paired = sorted(zip(FEATURE_COLS, vals), key=lambda x: abs(x[1]), reverse=True)
            label_map = {
                "contact_duration_seconds": "Long contact duration",
                "distance_meters":          "Very close proximity",
                "mask_status":              "No mask detected",
                "zone_multiplier":          "High-risk zone (ICU/isolation)",
                "mdr_patient_present":      "MDR patient in proximity",
                "repeated_contact_count":   "Repeated contact events",
                "same_room_duration":       "Extended same-room exposure",
                "ventilation_score":        "Poor ventilation",
            }
            return [label_map.get(feat, feat) for feat, _ in paired[:4]]
        except Exception as exc:
            logger.debug("explain() error: %s", exc)
            return []

    # ── Persist ───────────────────────────────────────────────────────────────
    def save(self):
        """Persist model + scaler to disk."""
        try:
            payload = {"model": self.model, "scaler": self.scaler,
                       "model_type": self.model_type, "metrics": self.metrics}
            path = os.path.join(self.model_dir, "latest_model.pkl")
            typed = os.path.join(
                self.model_dir,
                f"{'random_forest' if self.model_type == 'RandomForest' else 'xgboost'}_v1.pkl"
            )
            joblib.dump(payload, path)
            joblib.dump(payload, typed)
            logger.info("Model saved to %s", path)
        except Exception as exc:
            logger.error("save() error: %s", exc)

    def load(self):
        """Load model + scaler from disk."""
        try:
            path = os.path.join(self.model_dir, "latest_model.pkl")
            if not os.path.exists(path):
                logger.warning("No saved model found — training from scratch.")
                self.train()
                return
            payload = joblib.load(path)
            self.model      = payload["model"]
            self.scaler     = payload["scaler"]
            self.model_type = payload.get("model_type", "Unknown")
            self.metrics    = payload.get("metrics", {})
            self._explainer = shap.TreeExplainer(self.model)
            logger.info("Model loaded: %s", self.model_type)
        except Exception as exc:
            logger.error("load() error: %s — retraining.", exc)
            self.train()
