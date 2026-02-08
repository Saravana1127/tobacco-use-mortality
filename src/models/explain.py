from __future__ import annotations

import joblib
import pandas as pd
import shap

from src.utils.config import PATHS, PROCESSED_FILES, MODEL_FILES
from src.utils.io import read_csv


def main() -> None:
    df = read_csv(PATHS.data_processed / PROCESSED_FILES.final_dataset)

    # Same feature set used for training (no label / no attrib_deaths)
    drop_cols = ["high_mortality", "attrib_deaths"]
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # Load pipeline (preprocessor + model)
    pipe = joblib.load(PATHS.models_dir / MODEL_FILES.model)
    prep = pipe.named_steps["prep"]
    model = pipe.named_steps["model"]

    # Small sample for SHAP
    X_sample = X.sample(min(100, len(X)), random_state=42)

    X_trans = prep.transform(X_sample)

    # Use generic Explainer (works for RF and LR)
    explainer = shap.Explainer(model, X_trans)
    shap_values = explainer(X_trans)

    shap.summary_plot(shap_values, X_trans, show=True)


if __name__ == "__main__":
    main()
