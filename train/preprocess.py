import os
from typing import Tuple
import pandas as pd
import numpy as np


INPUT_COLUMNS = [
    "age",
    "gender",
    "weight_kg",
    "height_m",
    "body_temperature",
    "systolic_blood_pressure",
    "diastolic_blood_pressure",
    "derived_bmi",
    "derived_map",
    "derived_pulse_pressure",
    "derived_hrv",
    "sleep_hours",
    "meal_mins_ago",
    "meal_type",
    "activity_level",
    "stress_level",
    "diabetic",
]

TARGET_COLUMNS = [
    "target_heart_rate_bpm",
    "target_spo2_percent",
    "target_glucose_mg_dl",
]


def compute_derived(df: pd.DataFrame) -> pd.DataFrame:
    if "derived_bmi" not in df.columns or df["derived_bmi"].isna().any():
        if "weight_kg" in df.columns and "height_m" in df.columns:
            df["derived_bmi"] = df["weight_kg"] / (df["height_m"] ** 2)
    if "systolic_blood_pressure" in df.columns and "diastolic_blood_pressure" in df.columns:
        df["derived_pulse_pressure"] = df["systolic_blood_pressure"] - df["diastolic_blood_pressure"]
        df["derived_map"] = df["diastolic_blood_pressure"] + df["derived_pulse_pressure"] / 3.0
    if "derived_hrv" not in df.columns:
        if "derived_map" in df.columns:
            df["derived_hrv"] = 50.0 - (df["derived_map"] - 93.0) * 0.1
        else:
            df["derived_hrv"] = 50.0
    return df


def load_kaggle(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path)
    # Map/rename to align with our schema (handle multiple naming styles)
    rename_map = {
        "Age": "age",
        "age": "age",
        "Gender": "gender",
        "gender": "gender",
        "Weight(kg)": "weight_kg",
        "Weight (kg)": "weight_kg",
        "weight_kg": "weight_kg",
        "Height(m)": "height_m",
        "Height (m)": "height_m",
        "height_m": "height_m",
        "Body_Temperature": "body_temperature",
        "Body Temperature": "body_temperature",
        "body_temperature": "body_temperature",
        "Systolic_Blood_Pressure": "systolic_blood_pressure",
        "Systolic Blood Pressure": "systolic_blood_pressure",
        "systolic_blood_pressure": "systolic_blood_pressure",
        "Diastolic_Blood_Pressure": "diastolic_blood_pressure",
        "Diastolic Blood Pressure": "diastolic_blood_pressure",
        "diastolic_blood_pressure": "diastolic_blood_pressure",
        "SleepHours": "sleep_hours",
        "sleep_hours": "sleep_hours",
        "MealMinsAgo": "meal_mins_ago",
        "meal_mins_ago": "meal_mins_ago",
        "MealType": "meal_type",
        "meal_type": "meal_type",
        "ActivityLevel": "activity_level",
        "activity_level": "activity_level",
        "StressLevel": "stress_level",
        "stress_level": "stress_level",
        "Diabetic": "diabetic",
        "diabetic": "diabetic",
        "Heart_Rate": "target_heart_rate_bpm",
        "Heart Rate": "target_heart_rate_bpm",
        "Oxygen Saturation": "target_spo2_percent",
        "SpO2": "target_spo2_percent",
        "Glucose_Level": "target_glucose_mg_dl",
        "Glucose": "target_glucose_mg_dl",
        "Derived_HRV": "derived_hrv",
        "Derived_Pulse_Pressure": "derived_pulse_pressure",
        "Derived_BMI": "derived_bmi",
        "Derived_MAP": "derived_map",
    }
    for k, v in rename_map.items():
        if k in df.columns:
            df = df.rename(columns={k: v})

    # Ensure types and minimal cleaning
    if "gender" in df:
        df["gender"] = df["gender"].astype(str)
    if "diabetic" in df:
        df["diabetic"] = df["diabetic"].astype(int)
    else:
        df["diabetic"] = 0
    for col, default in [("sleep_hours", 7.0), ("meal_mins_ago", 120.0)]:
        if col not in df.columns:
            df[col] = default
    for col, default in [("meal_type", "none"), ("activity_level", "sedentary"), ("stress_level", "medium")]:
        if col not in df.columns:
            df[col] = default
    df = compute_derived(df)
    if "target_glucose_mg_dl" not in df.columns:
        base = 85.0
        bmi = df.get("derived_bmi", pd.Series([25.0] * len(df)))
        dmap = df.get("derived_map", pd.Series([95.0] * len(df)))
        diabetic = df.get("diabetic", pd.Series([0] * len(df)))
        df["target_glucose_mg_dl"] = (
            base + 1.2 * bmi + 0.3 * (dmap - 95.0).clip(lower=0) + 40.0 * (diabetic > 0).astype(int)
        )
    return df


def load_mimic(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path)
    # Expect a prepared CSV with similar columns already exported from MIMIC queries
    # Users must ensure deidentified, authorized use per PhysioNet DUA
    expected = {
        "age",
        "gender",
        "weight_kg",
        "height_m",
        "body_temperature",
        "systolic_blood_pressure",
        "diastolic_blood_pressure",
        "sleep_hours",
        "meal_mins_ago",
        "meal_type",
        "activity_level",
        "stress_level",
        "diabetic",
        "target_heart_rate_bpm",
        "target_spo2_percent",
        "target_glucose_mg_dl",
    }
    missing = [c for c in expected if c not in df.columns]
    if missing:
        # If the CSV isn't aligned, skip
        return pd.DataFrame()
    df = compute_derived(df)
    return df


def assemble_dataset(kaggle_path: str, mimic_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    kaggle_df = load_kaggle(kaggle_path)
    mimic_df = load_mimic(mimic_path)

    df = pd.concat([kaggle_df, mimic_df], ignore_index=True)
    if df.empty:
        raise RuntimeError("No data found. Please add kaggle_vitals.csv and/or mimic_vitals.csv under data/.")

    # Keep only required columns
    for col in INPUT_COLUMNS + TARGET_COLUMNS:
        if col not in df.columns:
            # Fill missing targets with NaN; rows with any missing target will be dropped
            df[col] = np.nan if col in TARGET_COLUMNS else None

    # Drop rows missing targets (glucose may have been synthesized above)
    df = df.dropna(subset=["target_heart_rate_bpm", "target_spo2_percent", "target_glucose_mg_dl"])

    X = df[INPUT_COLUMNS].copy()
    y = df[TARGET_COLUMNS].copy()

    return X, y

