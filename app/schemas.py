from pydantic import BaseModel, Field
from typing import Optional


class PredictRequest(BaseModel):
    # Demographics
    age: float = Field(..., ge=0, le=120)
    gender: str = Field(..., description="Male/Female/Other")

    # Anthropometric
    weight_kg: float = Field(..., gt=0)
    height_m: float = Field(..., gt=0)

    # Vital signs
    body_temperature: float = Field(..., description="Celsius")
    systolic_blood_pressure: float = Field(...)
    diastolic_blood_pressure: float = Field(...)

    # Derived metrics (optional; recomputed if missing)
    derived_bmi: Optional[float] = None
    derived_map: Optional[float] = None
    derived_pulse_pressure: Optional[float] = None
    derived_hrv: Optional[float] = None

    # Lifestyle
    sleep_hours: float
    meal_mins_ago: float
    meal_type: str
    activity_level: str
    stress_level: str

    # Health status
    diabetic: bool


class PredictResponse(BaseModel):
    predicted_heart_rate_bpm: float
    predicted_spo2_percent: float
    predicted_glucose_mg_dl: float

    # Extras echoed back
    derived_bmi: float
    derived_map: float
    derived_pulse_pressure: float
    derived_hrv: float
    risk_category: str



