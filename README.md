# MDR AI Surveillance System — Complete Integrated Project

## What's New in This Version

This is the **fully integrated** MDR system combining:
- **MDR_Cls-main** (existing face-recognition surveillance system)
- **MDR_Enhancement_Package** (MDR risk prediction UI + API)
- **files.zip** (trained XGBoost + Random Forest ML models)

### New Features Added
- ✅ **MDR Risk Dashboard** (`/mdr/risk-dashboard`) — analytics page with risk charts
- ✅ **AI Risk Prediction API** (`/mdr/api/predict`) — XGBoost model (winner), RF fallback, rule-based fallback
- ✅ **Patient Registration Enhanced** — 5-step wizard with 18 MDR clinical features
- ✅ **Patient Profile Enhanced** — MDR Risk section with score + recommendations
- ✅ **Dashboard Enhanced** — 4 MDR widgets + MDR Trend chart
- ✅ **Real Trained ML Models** — XGBoost (primary) + Random Forest (fallback)

---

## Project Structure

```
MDR_Integrated/
├── mdr_backend/
│   ├── app.py                          ← Flask app factory (patched: registers mdr_bp)
│   ├── config.py
│   ├── run.py
│   ├── requirements.txt                ← Updated: added xgboost
│   ├── mdr_model/                      ← NEW: Trained ML models
│   │   ├── xgb_model.joblib            ← XGBoost (primary, winner)
│   │   ├── rf_mdr_model.joblib         ← Random Forest (fallback)
│   │   ├── label_encoders.joblib       ← Categorical encoders
│   │   ├── metrics.json                ← Model performance metrics
│   │   └── mdr_predictor.py            ← MDRPredictor class
│   ├── routes/
│   │   ├── dashboard_routes.py         ← Patched: saves MDR prediction on patient registration
│   │   └── mdr_routes.py               ← NEW: /mdr/* API + page routes
│   └── services/
│       └── mdr_prediction_service.py   ← NEW: 3-tier prediction (XGBoost → RF → Rule-based)
└── mdr_frontend/
    ├── templates/
    │   ├── base.html                   ← Updated: MDR nav link + alert badge
    │   ├── dashboard.html              ← Updated: MDR widgets + trend chart
    │   ├── register_patient.html       ← Updated: 5-step registration wizard
    │   ├── patient_profile.html        ← Updated: MDR Risk section
    │   └── mdr_dashboard.html          ← NEW: MDR Risk Analytics page
    └── static/css/
        └── mdr_additions.css           ← NEW: MDR-specific styles
```

---

## Quick Start

### Prerequisites
- Python 3.10+
- MongoDB running locally on port 27017
- (Optional) CUDA GPU for face recognition acceleration

### 1. Install dependencies
```bash
cd mdr_backend
pip install -r requirements.txt
```

### 2. Set environment variables
Create `mdr_backend/.env`:
```
MONGO_URI=mongodb://localhost:27017/mdr_db
SECRET_KEY=your-secret-key-here
JWT_SECRET_KEY=your-jwt-secret-here
FLASK_ENV=development
```

### 3. Run the application
```bash
cd mdr_backend
python run.py
```

The app starts at **http://localhost:5000**

---

## MDR Prediction Model

The system uses a **3-tier fallback strategy**:

| Priority | Model | Description |
|----------|-------|-------------|
| 1 | **XGBoost** (xgb_model.joblib) | Primary — best AUC, from files.zip |
| 2 | **Random Forest** (rf_mdr_model.joblib) | Fallback if XGBoost fails |
| 3 | **Rule-Based** | Deterministic fallback — always works |

### Risk Thresholds
| Level | Probability |
|-------|-------------|
| Low | 0 – 40% |
| Moderate | 41 – 70% |
| High | 71 – 100% |

---

## New API Endpoints

| Method | URL | Description |
|--------|-----|-------------|
| POST | `/mdr/api/predict` | Run MDR risk prediction |
| GET | `/mdr/api/patient/<id>/risk` | Get latest prediction for patient |
| GET | `/mdr/api/dashboard-stats` | MDR stats for dashboard widgets |
| GET | `/mdr/api/all-predictions` | All predictions (table view) |
| GET | `/mdr/risk-dashboard` | MDR Risk Analytics page |

### Example API call
```bash
curl -X POST http://localhost:5000/mdr/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "patient_id": "P001",
    "Previous_MDR_Infection": 1,
    "ICU_Admission": 1,
    "Carbapenem_Usage": 1,
    "Age": 65
  }'
```

---

## MongoDB Collections Added
- `mdr_predictions` — AI risk scores per patient (auto-created on first write)

