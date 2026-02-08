from __future__ import annotations

import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)

from src.utils.config import PATHS, PROCESSED_FILES, MODEL_FILES, SETTINGS
from src.utils.io import read_csv


def main() -> None:
    df = read_csv(PATHS.data_processed / PROCESSED_FILES.final_dataset)

    y = df["high_mortality"].astype(int)

    # Avoid leakage: do not include attrib_deaths if it was used to create label
    drop_cols = ["high_mortality", "attrib_deaths"]
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=SETTINGS.random_state,
        stratify=y
    )

    model = joblib.load(PATHS.models_dir / MODEL_FILES.model)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print("Accuracy :", round(accuracy_score(y_test, y_pred), 4))
    print("Precision:", round(precision_score(y_test, y_pred, zero_division=0), 4))
    print("Recall   :", round(recall_score(y_test, y_pred, zero_division=0), 4))
    print("F1       :", round(f1_score(y_test, y_pred, zero_division=0), 4))
    print("ROC-AUC  :", round(roc_auc_score(y_test, y_proba), 4))
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred, zero_division=0))


if __name__ == "__main__":
    main()
