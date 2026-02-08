from __future__ import annotations

import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import roc_auc_score

from src.utils.config import PATHS, PROCESSED_FILES, MODEL_FILES, SETTINGS
from src.utils.io import read_csv


def main() -> None:
    df = read_csv(PATHS.data_processed / PROCESSED_FILES.final_dataset)

    # Target
    y = df["high_mortality"].astype(int)

    # Features (keep attrib_deaths as a feature? NO -> leakage, remove it)
    drop_cols = ["high_mortality", "attrib_deaths"]
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # Split columns
    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    # Preprocessing
    num_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    cat_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,  # small dataset => keep more for training
        random_state=SETTINGS.random_state,
        stratify=y
    )

    # Baseline model
    lr = Pipeline(steps=[
        ("prep", preprocessor),
        ("model", LogisticRegression(max_iter=1000, random_state=SETTINGS.random_state)),
    ])

    # Stronger model
    rf = Pipeline(steps=[
        ("prep", preprocessor),
        ("model", RandomForestClassifier(
            n_estimators=500,
            random_state=SETTINGS.random_state,
            class_weight="balanced",
        )),
    ])

    lr.fit(X_train, y_train)
    rf.fit(X_train, y_train)

    lr_auc = roc_auc_score(y_test, lr.predict_proba(X_test)[:, 1])
    rf_auc = roc_auc_score(y_test, rf.predict_proba(X_test)[:, 1])

    print(f"LogisticRegression ROC-AUC: {lr_auc:.4f}")
    print(f"RandomForest ROC-AUC:      {rf_auc:.4f}")

    best_model = rf if rf_auc >= lr_auc else lr
    best_name = "RandomForest" if best_model is rf else "LogisticRegression"
    print("Selected best model:", best_name)

    PATHS.models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, PATHS.models_dir / MODEL_FILES.model)
    print("Saved model to:", PATHS.models_dir / MODEL_FILES.model)


if __name__ == "__main__":
    main()
