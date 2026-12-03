
# ==========================================
# Diabetes ML Model Training Script
# ==========================================

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


# ==========================================
# 1. Project Paths
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "diabetes.csv"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

MODEL_PATH = ARTIFACTS_DIR / "diabetes_random_forest.joblib"

METRICS_PATH = ARTIFACTS_DIR / "evaluation_metrics.json"

RANDOM_STATE = 42


# ==========================================
# 2. Load Dataset
# ==========================================

def load_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    print("\n========== DATASET INFORMATION ==========")

    print("Dataset shape:", df.shape)

    print("\nDataset information:")
    df.info()

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nTarget distribution:")
    print(df["Outcome"].value_counts())

    print("\nTarget percentages:")
    print(df["Outcome"].value_counts(normalize=True) * 100)

    return df


# ==========================================
# 3. Prepare Features and Target
# ==========================================

def prepare_data(df):

    if "Outcome" not in df.columns:
        raise ValueError(
            "The dataset must contain an Outcome column."
        )

    X = df.drop(columns=["Outcome"]).copy()
    y = df["Outcome"].copy()

    expected_features = [
        "Pregnancies",
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
        "DiabetesPedigreeFunction",
        "Age"
    ]

    if list(X.columns) != expected_features:
        raise ValueError(
            "Dataset feature columns do not match "
            f"the expected order: {expected_features}"
        )

    # Columns where zero is considered
    # an invalid measurement.

    zero_as_missing = [
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI"
    ]

    # Replace invalid zeros with NaN.

    X[zero_as_missing] = X[zero_as_missing].replace(
        0,
        np.nan
    )

    print("\nMissing values after zero handling:")
    print(X.isnull().sum())

    return X, y


# ==========================================
# 4. Split Dataset
# ==========================================

def split_dataset(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\n========== DATA SPLIT ==========")

    print("Training samples:", X_train.shape[0])
    print("Testing samples:", X_test.shape[0])

    return X_train, X_test, y_train, y_test


# ==========================================
# 5. Build and Train Model
# ==========================================

def train_model(X_train, y_train):

    rf_pipeline = Pipeline([

        (
            "imputer",
            SimpleImputer(strategy="median")
        ),

        (
            "classifier",
            RandomForestClassifier(
                n_estimators=200,
                max_depth=5,
                min_samples_split=10,
                min_samples_leaf=1,
                max_features="log2",
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1
            )
        )

    ])

    rf_pipeline.fit(X_train, y_train)

    print("\nRandom Forest training completed!")

    return rf_pipeline


# ==========================================
# 6. Evaluate Model
# ==========================================

def evaluate_model(model, X_test, y_test):

    y_pred = model.predict(X_test)

    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Accuracy": float(
            accuracy_score(y_test, y_pred)
        ),

        "Precision": float(
            precision_score(y_test, y_pred)
        ),

        "Recall": float(
            recall_score(y_test, y_pred)
        ),

        "F1 Score": float(
            f1_score(y_test, y_pred)
        ),

        "ROC-AUC": float(
            roc_auc_score(y_test, y_prob)
        )
    }

    print("\n========== MODEL EVALUATION ==========")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.3f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    return metrics


# ==========================================
# 7. Save Model and Metrics
# ==========================================

def save_artifacts(model, metrics):

    ARTIFACTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save trained model.

    joblib.dump(model, MODEL_PATH)

    print("\nOptimized Random Forest saved successfully!")
    print("Model path:", MODEL_PATH)

    # Save evaluation metrics.

    with open(METRICS_PATH, "w", encoding="utf-8") as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    print("\nEvaluation metrics saved successfully!")
    print("Metrics path:", METRICS_PATH)


# ==========================================
# 8. Verify Saved Model
# ==========================================

def verify_saved_model(X_test, y_test):

    loaded_model = joblib.load(MODEL_PATH)

    test_prediction = loaded_model.predict(X_test)

    reloaded_accuracy = accuracy_score(
        y_test,
        test_prediction
    )

    print("\n========== MODEL RELOAD TEST ==========")

    print(
        "Reloaded model accuracy:",
        round(reloaded_accuracy, 4)
    )

    return reloaded_accuracy


# ==========================================
# 9. Main Execution
# ==========================================

def main():

    print("Starting Diabetes ML Training Pipeline...")

    df = load_dataset()

    X, y = prepare_data(df)

    X_train, X_test, y_train, y_test = split_dataset(X, y)

    model = train_model(X_train, y_train)

    metrics = evaluate_model(
        model,
        X_test,
        y_test
    )

    save_artifacts(
        model,
        metrics
    )

    verify_saved_model(
        X_test,
        y_test
    )

    print("\nTraining pipeline completed successfully!")


if __name__ == "__main__":
    main()
