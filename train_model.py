"""Train, evaluate, and save the Titanic survival Random Forest model.

Run once from the project folder:
    python train_model.py

The Streamlit app loads the saved model; it does not train on every rerun.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "train.csv"
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "titanic.joblib"
MODEL_INFO_PATH = MODELS_DIR / "model_info.json"

FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
CATEGORICAL_FEATURES = ["Sex", "Embarked"]
TARGET = "Survived"


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Download Kaggle's Titanic train.csv and place it in data/train.csv."
        )

    df = pd.read_csv(DATA_PATH)
    required_columns = FEATURES + [TARGET]
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(f"train.csv is missing required columns: {missing_columns}")

    print("Original dataset:", df.shape)
    print("Missing values in selected columns:")
    print(df[required_columns].isna().sum())

    data = df[required_columns].copy()
    data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce")
    data = data.dropna(subset=[TARGET])
    data[TARGET] = data[TARGET].astype(int)

    age_median = float(data["Age"].median())
    embarked_mode = data["Embarked"].mode(dropna=True)
    embarked_fill = str(embarked_mode.iloc[0]) if not embarked_mode.empty else "S"
    fare_median = float(data["Fare"].median())

    data["Age"] = data["Age"].fillna(age_median)
    data["Embarked"] = data["Embarked"].fillna(embarked_fill)
    data["Fare"] = data["Fare"].fillna(fare_median)

    print("\nRows used for modelling:", len(data))
    print("Age missing values filled with median:", round(age_median, 2))
    print("Embarked missing values filled with mode:", embarked_fill)

    X = pd.get_dummies(
        data[FEATURES],
        columns=CATEGORICAL_FEATURES,
        dtype=int,
    )
    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = float(accuracy_score(y_test, predictions))
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])

    print("\n--- Model evaluation ---")
    print(f"Accuracy: {accuracy:.3f}")
    print("Confusion matrix (rows = actual [0, 1], columns = predicted [0, 1]):")
    print(matrix)
    print("\nClassification report:")
    print(classification_report(y_test, predictions, labels=[0, 1], zero_division=0))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    model_info = {
        "accuracy": round(accuracy, 4),
        "rows_used": int(len(data)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "age_median": round(age_median, 4),
        "embarked_mode": embarked_fill,
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_labels": ["Did not survive", "Survived"],
        "feature_columns": list(model.feature_names_in_),
    }
    MODEL_INFO_PATH.write_text(json.dumps(model_info, indent=2), encoding="utf-8")

    print(f"\nSaved model: {MODEL_PATH}")
    print(f"Saved evaluation summary: {MODEL_INFO_PATH}")
    print("Model input columns:", list(model.feature_names_in_))

    saved_model = joblib.load(MODEL_PATH)
    example = pd.DataFrame([{
        "Pclass": 1,
        "Sex": "female",
        "Age": 29.0,
        "SibSp": 0,
        "Parch": 0,
        "Fare": 80.0,
        "Embarked": "C",
    }])
    example_encoded = pd.get_dummies(
        example,
        columns=CATEGORICAL_FEATURES,
        dtype=int,
    ).reindex(columns=saved_model.feature_names_in_, fill_value=0)
    print("Example passenger prediction:", int(saved_model.predict(example_encoded)[0]))


if __name__ == "__main__":
    main()
