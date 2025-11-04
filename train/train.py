import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.multioutput import MultiOutputRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from preprocess import assemble_dataset, INPUT_COLUMNS, TARGET_COLUMNS


def main():
    kaggle_path = os.getenv("KAGGLE_DATA_PATH", "data/kaggle_vitals.csv")
    mimic_path = os.getenv("MIMIC_DATA_PATH", "data/mimic_vitals.csv")
    artifacts_dir = os.getenv("ARTIFACTS_DIR", "artifacts")
    os.makedirs(artifacts_dir, exist_ok=True)

    X, y = assemble_dataset(kaggle_path, mimic_path)

    categorical_cols = ["gender", "meal_type", "activity_level", "stress_level"]
    numeric_cols = [c for c in INPUT_COLUMNS if c not in categorical_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ("num", "passthrough", numeric_cols),
        ]
    )

    model = MultiOutputRegressor(
        RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    )

    pipeline = Pipeline(steps=[("pre", preprocessor), ("model", model)])

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_val)
    mae_hr = mean_absolute_error(y_val[TARGET_COLUMNS[0]], y_pred[:, 0])
    mae_spo2 = mean_absolute_error(y_val[TARGET_COLUMNS[1]], y_pred[:, 1])
    mae_glu = mean_absolute_error(y_val[TARGET_COLUMNS[2]], y_pred[:, 2])
    print(
        f"Validation MAE -> HR: {mae_hr:.2f}, SpO2: {mae_spo2:.2f}, Glucose: {mae_glu:.2f}"
    )

    # Fit final model on all data
    pipeline.fit(X, y)

    # Persist
    # We split the pipeline to mirror the runtime loader: save encoder separate from model
    # Fit standalone preprocessor and transform
    preprocessor.fit(X)
    X_enc = preprocessor.transform(X)
    model.fit(X_enc, y)

    joblib.dump(model, os.path.join(artifacts_dir, "model.joblib"))
    joblib.dump(
        {
            "encoder": preprocessor,
            "feature_order": INPUT_COLUMNS,
            "target_columns": TARGET_COLUMNS,
        },
        os.path.join(artifacts_dir, "preprocessor.joblib"),
    )
    print(f"Saved artifacts to {artifacts_dir}")


if __name__ == "__main__":
    main()



