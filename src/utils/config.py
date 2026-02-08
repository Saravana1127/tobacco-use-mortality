from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    project_root: Path = Path(__file__).resolve().parents[2]
    data_raw: Path = project_root / "data" / "raw"
    data_processed: Path = project_root / "data" / "processed"
    models_dir: Path = project_root / "models"


@dataclass(frozen=True)
class DataFiles:
    smokers: str = "smokers.csv"
    admissions: str = "admissions.csv"
    fatalities: str = "fatalities.csv"
    metrics: str = "metrics.csv"
    prescriptions: str = "prescriptions.csv"


@dataclass(frozen=True)
class ProcessedFiles:
    final_dataset: str = "final_dataset.csv"


@dataclass(frozen=True)
class ModelFiles:
    model: str = "model.pkl"
    preprocessor: str = "scaler.pkl"  # keep name consistent with your structure


@dataclass(frozen=True)
class Settings:
    random_state: int = 42

    # Target selection from fatalities.csv
    fatalities_metric: str = "Attributable number"
    fatalities_diagnosis: str = "All deaths"

    # Create a binary classification label (needed for accuracy/F1/ROC-AUC as PDF suggests)
    label_strategy: str = "median_by_sex"

    # Add admissions feature (optional)
    use_admissions_feature: bool = True


PATHS = Paths()
DATA_FILES = DataFiles()
PROCESSED_FILES = ProcessedFiles()
MODEL_FILES = ModelFiles()
SETTINGS = Settings()
