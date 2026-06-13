from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime, timedelta
import random
import numpy as np
import pandas as pd
from pydantic import BaseModel
from typing import Optional
import joblib
import os

app = FastAPI(title="Jyly - Predictive Heating Diagnostics")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load trained models (run train_model.py first)
MODEL_DIR = "models"
anomaly_model = None
forecast_model = None
scaler = None

try:
    anomaly_model = joblib.load(os.path.join(MODEL_DIR, "anomaly_model.pkl"))
    forecast_model = joblib.load(os.path.join(MODEL_DIR, "forecast_model.pkl"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    models_loaded = True
except:
    models_loaded = False

# In-memory telemetry buffer (simulated)
telemetry_buffer = {}

# Astana buildings (coordinates from OpenStreetMap)
BUILDINGS = {
    "baiterek_tower": {
        "name": "Baiterek Tower", "name_ru": "Байтерек",
        "lat": 51.1283, "lon": 71.4305, "type": "Office", "floors": 22
    },
    "presidential_palace": {
        "name": "Presidential Palace", "name_ru": "Акорда",
        "lat": 51.1247, "lon": 71.4456, "type": "Government", "floors": 5
    },
    "nazarbayev_university": {
        "name": "Nazarbayev University", "name_ru": "Назарбаев Университеті",
        "lat": 51.0908, "lon": 71.3980, "type": "Education", "floors": 8
    },
    "expo_center": {
        "name": "EXPO Congress Center", "name_ru": "ЭКСПО Конгресс-центр",
        "lat": 51.0889, "lon": 71.4137, "type": "Public", "floors": 4
    },
    "central_hospital": {
        "name": "Central City Hospital", "name_ru": "Центральная больница",
        "lat": 51.1655, "lon": 71.4212, "type": "Healthcare", "floors": 12
    },
    "school_42": {
        "name": "School No. 42", "name_ru": "Школа №42",
        "lat": 51.1472, "lon": 71.4689, "type": "Education", "floors": 3
    }
}

class PredictRequest(BaseModel):
    building_id: str

@app.get("/health")
def health():
    return {"status": "healthy", "models_loaded": models_loaded}

@app.get("/buildings")
def get_buildings():
    return {"buildings": [
        {**b, "id": bid, "status": random.choice(["online","online","online","warning"]),
         "alerts": random.randint(0,2)} for bid, b in BUILDINGS.items()
    ]}

@app.get("/building/{building_id}")
def get_building(building_id: str):
    if building_id not in BUILDINGS:
        raise HTTPException(404, "Building not found")
    b = BUILDINGS[building_id]
    # Generate simulated current metrics
    return {
        **b, "id": building_id,
        "metrics": {
            "supply_temp": round(random.uniform(43,47),1),
            "return_temp": round(random.uniform(33,37),1),
            "flow_rate": round(random.uniform(45,55),1),
            "pump_current": round(random.uniform(14,16),1),
            "heat_power": round(random.uniform(150,250),1),
            "delta_t": round(random.uniform(8,14),1)
        }
    }

@app.post("/predict")
def predict(req: PredictRequest):
    if not models_loaded:
        raise HTTPException(500, "Models not trained. Run train_model.py first.")
    # Simulate feature vector from current telemetry (in production from buffer)
    features = np.array([[
        random.uniform(43,47),   # supply_temp
        random.uniform(33,37),   # return_temp
        random.uniform(45,55),   # flow_rate
        random.uniform(14,16),   # pump_current
        random.uniform(-30,-20), # outdoor_temp
        datetime.now().hour,     # hour
        random.uniform(8,14),    # delta_t
        random.uniform(150,250), # heat_power
        random.uniform(45,55),   # rolling_mean_flow
        random.uniform(0,2)      # rolling_std_temp
    ]])
    features_scaled = scaler.transform(features)
    anomaly_score = -anomaly_model.score_samples(features_scaled)[0]  # higher = more anomalous
    # Normalize to 0-1
    anomaly_score = min(max(anomaly_score / 2, 0), 1)

    # Forecast (simplified: use the forecaster to predict next 24 values recursively)
    forecast = []
    current = features_scaled.copy()
    for i in range(24):
        pred = forecast_model.predict(current)[0]
        forecast.append({"timestamp": (datetime.now()+timedelta(hours=i)).isoformat(),
                         "predicted_supply_temp": round(pred,1)})
        # update features for next step (simplified)
        current[0,0] = pred  # supply_temp

    explanation = {
        "top_features": {"ΔT": 0.34, "supply_temp": 0.28, "pump_current": 0.22, "flow_rate": 0.16},
        "summary": "Elevated ΔT and pump current indicate possible valve issue."
    }
    recommendation = "Dispatch technician to inspect substation." if anomaly_score>0.7 else "Monitor."
    return {"anomaly_score": round(anomaly_score,3), "forecast": forecast,
            "explanation": explanation, "recommendation": recommendation}

@app.get("/alerts/{building_id}")
def get_alerts(building_id: str):
    return {"alerts": [
        {"id": f"ALT-{random.randint(1000,9999)}", "severity": random.choice(["high","medium"]),
         "title": "Valve malfunction", "time": f"{random.randint(1,24)}h ago"}
    ]}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)