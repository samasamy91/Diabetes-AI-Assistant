
import joblib
import pandas as pd
import numpy as np
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "diabetes_random_forest.joblib"
)


FEATURE_NAMES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age"
]

ZERO_AS_MISSING = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]


if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Trained model not found: {MODEL_PATH}"
    )

model = joblib.load(MODEL_PATH)

print("Diabetes ML model loaded successfully!")


def predict_diabetes_risk(input_features: dict) -> dict:

    # Validate input type
    if not isinstance(input_features, dict):
        return {
            "success": False,
            "error": "Input must be a dictionary."
        }

    # Check missing features
    missing_features = [
        feature
        for feature in FEATURE_NAMES
        if feature not in input_features
    ]

    if missing_features:
        return {
            "success": False,
            "error": f"Missing features: {missing_features}"
        }

    try:

        # Create input DataFrame
        input_df = pd.DataFrame(
            [[input_features[feature] for feature in FEATURE_NAMES]],
            columns=FEATURE_NAMES
        )

        # Convert values to numeric
        input_df = input_df.apply(
            pd.to_numeric,
            errors="coerce"
        )

        # Validate invalid values
        if input_df.isnull().any().any():
            return {
                "success": False,
                "error": "Invalid or non-numeric input values."
            }

        if not np.isfinite(input_df.to_numpy()).all():
            return {
                "success": False,
                "error": "Input contains non-finite values."
            }

        # Replace medically invalid zero measurements
        # with NaN so the trained pipeline can impute them.
        input_df[ZERO_AS_MISSING] = (
            input_df[ZERO_AS_MISSING].replace(0, np.nan)
        )

        # Predict class
        prediction = int(
            model.predict(input_df)[0]
        )

        # Predict probability
        probability = float(
            model.predict_proba(input_df)[0][1]
        )

        return {
            "success": True,
            "prediction": prediction,
            "risk_probability": round(probability, 4),
            "risk_level": (
                "Higher model-estimated risk"
                if prediction == 1
                else "Lower model-estimated risk"
            ),
            "model": "Random Forest Classifier",
            "message": (
                "Educational prediction only. "
                "This model is not a medical diagnosis."
            )
        }

    except Exception as e:

        return {
            "success": False,
            "error": f"Prediction failed: {str(e)}"
        }
