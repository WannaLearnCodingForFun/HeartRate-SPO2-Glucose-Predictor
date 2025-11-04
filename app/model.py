import os
from typing import Any, Dict
import joblib
import pandas as pd


class ModelBundle:
    def __init__(self, artifacts_dir: str) -> None:
        self.artifacts_dir = artifacts_dir
        self.model = None
        self.preprocessor: Dict[str, Any] = {}

    def load(self) -> None:
        model_path = os.path.join(self.artifacts_dir, "model.joblib")
        preproc_path = os.path.join(self.artifacts_dir, "preprocessor.joblib")
        self.model = joblib.load(model_path)
        self.preprocessor = joblib.load(preproc_path)

    def predict(self, features: Dict[str, Any]):
        encoder = self.preprocessor["encoder"]
        feature_order = self.preprocessor["feature_order"]

        # Build a single-row DataFrame with named columns to match training
        row_dict = {key: features.get(key) for key in feature_order}
        X_df = pd.DataFrame([row_dict], columns=feature_order)
        X_enc = encoder.transform(X_df)
        y_pred = self.model.predict(X_enc)[0]
        return {
            "predicted_heart_rate_bpm": float(y_pred[0]),
            "predicted_spo2_percent": float(y_pred[1]),
            "predicted_glucose_mg_dl": float(y_pred[2]),
        }

