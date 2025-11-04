import os
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from .schemas import PredictRequest, PredictResponse
from .model import ModelBundle


ARTIFACTS_DIR = os.getenv("ARTIFACTS_DIR", "artifacts")

app = FastAPI(title="Vitals Predictor", version="0.1.0")

app.mount("/static", StaticFiles(directory="static"), name="static")

model_bundle = ModelBundle(ARTIFACTS_DIR)
try:
    model_bundle.load()
    loaded = True
except Exception:
    loaded = False


@app.get("/", response_class=HTMLResponse)
def root_page():
    index_path = os.path.join("static", "index.html")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            return HTMLResponse(f.read())
    return HTMLResponse("<h1>Vitals Predictor API</h1>")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": loaded}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest):
    # Compute derived fields if missing
    bmi = payload.derived_bmi
    if bmi is None:
        bmi = payload.weight_kg / (payload.height_m ** 2)

    pulse_pressure = payload.derived_pulse_pressure
    if pulse_pressure is None:
        pulse_pressure = payload.systolic_blood_pressure - payload.diastolic_blood_pressure

    mean_arterial_pressure = payload.derived_map
    if mean_arterial_pressure is None:
        mean_arterial_pressure = payload.diastolic_blood_pressure + pulse_pressure / 3.0

    hrv = payload.derived_hrv if payload.derived_hrv is not None else max(5.0, 100.0 - payload.stress_level.count("high") * 10.0)

    features = {
        "age": payload.age,
        "gender": payload.gender,
        "weight_kg": payload.weight_kg,
        "height_m": payload.height_m,
        "body_temperature": payload.body_temperature,
        "systolic_blood_pressure": payload.systolic_blood_pressure,
        "diastolic_blood_pressure": payload.diastolic_blood_pressure,
        "derived_bmi": bmi,
        "derived_map": mean_arterial_pressure,
        "derived_pulse_pressure": pulse_pressure,
        "derived_hrv": hrv,
        "sleep_hours": payload.sleep_hours,
        "meal_mins_ago": payload.meal_mins_ago,
        "meal_type": payload.meal_type,
        "activity_level": payload.activity_level,
        "stress_level": payload.stress_level,
        "diabetic": int(payload.diabetic),
    }

    if not loaded:
        return PredictResponse(
            predicted_heart_rate_bpm=0.0,
            predicted_spo2_percent=0.0,
            predicted_glucose_mg_dl=0.0,
            derived_bmi=features["derived_bmi"],
            derived_map=features["derived_map"],
            derived_pulse_pressure=features["derived_pulse_pressure"],
            derived_hrv=features["derived_hrv"],
            risk_category=_risk_category(features),
        )

    preds = model_bundle.predict(features)
    return PredictResponse(
        predicted_heart_rate_bpm=preds["predicted_heart_rate_bpm"],
        predicted_spo2_percent=preds["predicted_spo2_percent"],
        predicted_glucose_mg_dl=preds["predicted_glucose_mg_dl"],
        derived_bmi=features["derived_bmi"],
        derived_map=features["derived_map"],
        derived_pulse_pressure=features["derived_pulse_pressure"],
        derived_hrv=features["derived_hrv"],
        risk_category=_risk_category(features),
    )


def _risk_category(features):
    risk_points = 0
    risk_points += 1 if features["derived_bmi"] >= 30 else 0
    risk_points += 1 if features["derived_map"] >= 110 else 0
    risk_points += 1 if features["diabetic"] == 1 else 0
    stress = str(features["stress_level"]).lower()
    if "high" in stress:
        risk_points += 1
    if risk_points >= 3:
        return "high"
    if risk_points == 2:
        return "moderate"
    return "low"



