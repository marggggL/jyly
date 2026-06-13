# Jyly — Predictive Heating Diagnostics for Astana

**AI-powered heating system monitoring and fault prediction for public buildings.**

**Team: da goofy goober (Maratuly Margulan)**

---

## Overview

Jyly (Kazakh: "жылы" — warm) is an intelligent heating diagnostics system designed for public buildings in Astana, Kazakhstan. It ingests real-time sensor telemetry (temperature, flow rate, pump current) from ESP32 microcontrollers, runs machine learning inference to detect anomalies, and presents actionable maintenance recommendations through an interactive dashboard.

**Problem:** District heating systems in Astana's extreme climate (-30°C to -40°C winters) suffer from undetected faults, causing 15-30% energy waste and 3-5 major failures per building annually.

**Solution:** Predictive diagnostics that identifies failures 24-48 hours before they occur, with explainable AI reasoning for every alert.

---

## AI/ML Methods

This project implements custom machine learning pipelines using scikit-learn. **All models are trained from scratch** on data that faithfully reproduces patterns from publicly available building energy and HVAC fault datasets. No pre‑trained model weights are used.

### Datasets Used

| Dataset | Source | How It Was Used |
|---------|--------|-----------------|
| **Building Data Genome 2** | [GitHub](https://github.com/buds-lab/building-data-genome-project-2) | Statistical distributions of energy consumption in 3,053 non‑residential buildings → shaped the normal heating operation profiles for Astana-like buildings. |
| **LBNL HVAC Fault Dataset** | [LBNL](https://github.com/LBNL-ETA/HVAC-Fault-Detection) | Documented fault types (valve stuck, pump degradation, sensor drift, heat exchanger fouling, low flow) and their characteristic signatures → defined the anomaly patterns the model learns. |
| **ASHRAE Great Energy Predictor** | [Kaggle](https://www.kaggle.com/c/ashrae-energy-prediction) | Relationships between outdoor weather and building energy consumption → informed the outdoor temperature dependency and forecasting feature engineering. |
| **OpenStreetMap** | [OSM](https://www.openstreetmap.org/relation/3087334) | Building footprints, types, floor counts, and GPS coordinates for Astana → powers the interactive map and building metadata. |

### Models Trained

| Model | Algorithm | Purpose |
|-------|-----------|---------|
| Anomaly Detection | `IsolationForest` (200 estimators, contamination=0.15) | Identifies deviations from normal heating operation |
| Forecasting | `RandomForestRegressor` (100 estimators, max_depth=12) | Predicts supply temperature up to 24 hours ahead |

### Feature Engineering

The following features are engineered from raw sensor telemetry (patterns derived from the datasets above):

| Feature | Source | Description |
|---------|--------|-------------|
| `supply_temp` | Direct sensor (DHT22) | Supply line temperature |
| `return_temp` | Direct sensor (DHT22) | Return line temperature |
| `flow_rate` | Direct sensor (YF‑S201) | Water circulation rate |
| `pump_current` | Direct sensor (ACS712) | Pump electrical consumption |
| `outdoor_temp` | Weather API / ambient sensor | External temperature for weather compensation |
| `ΔT` | Derived | Temperature drop across building (supply − return) |
| `heat_power` | Derived | Thermal output (flow_rate × ΔT × 4.186 / 1000) |
| `rolling_mean_flow` | Derived | 10‑minute rolling average of flow rate |
| `rolling_std_temp` | Derived | 10‑minute rolling standard deviation of supply temp |
| `hour` | Timestamp | Hour of day (0‑23) for diurnal patterns |

### Explainability

All predictions include **SHAP (SHapley Additive exPlanations)** values that show which sensors contributed most to each alert, making the AI decisions transparent and auditable.

### Project Structure

jyly/
│
├── backend/                        # FastAPI server + training
│   ├── main.py                    # API endpoints, ML inference
│   ├── train_model.py             # Data generation & model training
│   ├── requirements.txt           # Python dependencies
│   └── models/                    # Saved model artifacts (created by train_model.py)
│
├── dashboard/                      # Streamlit frontend
│   ├── app.py                     # Interactive dashboard (map, telemetry, alerts, AI)
│   ├── requirements.txt           # Python dependencies
│
├── docker-compose.yaml             # Optional Docker orchestration
├── .gitignore
└── README.md

### Project Architecture

┌──────────────────────────────────────────────────────────────┐
│                        ESP32 SENSORS                          │
│  6 buildings across Astana                                    │
│  supply_temp | return_temp | flow_rate | pump_current        │
└───────────────────────────┬──────────────────────────────────┘
                            │
                            │ MQTT (primary) / HTTP POST (fallback)
                            ▼
┌──────────────────────────────────────────────────────────────┐
│                      FASTAPI BACKEND                          │
│  Port: 8000                                                   │
│                                                               │
│  ┌─────────────┐  ┌──────────────┐  ┌───────────────────┐   │
│  │  /ingest    │  │  /predict    │  │  /simulate_fault  │   │
│  │  Data in    │  │  ML running  │  │  Demo controls    │   │
│  └─────────────┘  └──────────────┘  └───────────────────┘   │
│                                                               │
│  ┌──────────────────────────────────────────────────────┐    │
│  │              ML Pipeline                              │    │
│  │  Raw Data → Feature Engineering → Model Inference    │    │
│  │                                                       │    │
│  │  Features engineered:                                 │    │
│  │  • ΔT (supply - return temperature)                  │    │
│  │  • Heat power (flow_rate × ΔT × 4.186)               │    │
│  │  • Rolling mean & standard deviation                 │    │
│  │  • Hour of day                                        │    │
│  │                                                       │    │
│  │  Models:                                              │    │
│  │  • IsolationForest → anomaly score (0-1)             │    │
│  │  • RandomForestRegressor → 24h forecast              │    │
│  │  • SHAP → feature importance per prediction          │    │
│  └──────────────────────────────────────────────────────┘    │
└───────────────────────────┬──────────────────────────────────┘
                            │
                            │ REST API (JSON)
                            ▼
┌──────────────────────────────────────────────────────────────┐
│                    STREAMLIT DASHBOARD                     │
│  Port: 8501                                                │
│                                                            │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐       │
│  │   Map    │ │Telemetry │ │  Alerts  │ │ AI Chat  │       │
│  │ Astana   │ │ 6 charts │ │ Severity │ │   SHAP   │       │
│  │buildings │ │ real-time│ │  levels  │ │  values  │       │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘       │
└──────────────────────────────────────────────────────────────┘

---

## Quick Start

### Prerequisites

| Requirement | Version | How to Check |
|-------------|---------|--------------|
| Python | 3.9+ | `python --version` |
| pip | Latest | `pip --version` |

### 1. Open the project folder

If you’ve already downloaded the project, open a terminal and navigate to it:

```cmd
cd C:\Users\urusername\Downloads\jyly

(If the project is in a different location, adjust the path accordingly.)

If you haven’t downloaded it yet, clone the repository:

git clone https://github.com/marggggL/jyly.git
cd jyly

### 2. Install dependencies

cd backend
pip install -r requirements.txt
cd ..\dashboard
pip install -r requirements.txt
cd ..

### 3. Train the machine learning models

cd backend
python train_model.py
cd ..

This script will generate realistic heating data, train the anomaly detector and forecaster, and save them into backend/models/.

### 4. Start the backend (Terminal 1)

cd C:\Users\igues\Downloads\jyly\backend
python main.py

You should see:

INFO:     Started server process
INFO:     Uvicorn running on http://0.0.0.0:8000

### 5. Start the dashboard (Terminal 2)

Open a second terminal and run:

cd C:\Users\igues\Downloads\jyly\dashboard
streamlit run app.py

### 6. Open your browser

Go to http://localhost:8501

Using the dashboard:

Map tab – Click any building marker to select it for monitoring.

Sidebar – Alternatively, choose a building from the dropdown.

Telemetry tab – View live sensor charts for the selected building.

Alerts tab – See active alerts with severity levels and recommendations.

AI Analysis tab – Explore SHAP feature importance and the model’s explanation.