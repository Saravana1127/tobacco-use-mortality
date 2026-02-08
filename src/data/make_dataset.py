from __future__ import annotations

import pandas as pd

from src.utils.config import PATHS, DATA_FILES, PROCESSED_FILES, SETTINGS
from src.utils.io import read_csv, write_csv
from src.data.clean import parse_year_to_int, coerce_numeric
from src.data.features import make_label_median_by_sex


def build_target_from_fatalities(fatalities: pd.DataFrame) -> pd.DataFrame:
    # Ensure expected headers if missing
    if "Year" not in fatalities.columns or "Metric" not in fatalities.columns:
        fatalities.columns = ["Year", "ICD10 Code", "ICD10 Diagnosis", "Diagnosis Type", "Metric", "Sex", "Value"]

    df = fatalities.copy()
    df["Year"] = df["Year"].apply(parse_year_to_int)
    df["Value"] = coerce_numeric(df["Value"])

    # Select smoking-attributable "All deaths"
    df = df[
        (df["Metric"] == SETTINGS.fatalities_metric) &
        (df["ICD10 Diagnosis"] == SETTINGS.fatalities_diagnosis)
    ][["Year", "Sex", "Value"]].dropna()

    # Rename to the regression target column (we'll binarize later)
    df = df.rename(columns={"Value": "attrib_deaths"})
    return df


def build_smokers(smokers: pd.DataFrame) -> pd.DataFrame:
    df = smokers.copy()
    df["Year"] = df["Year"].apply(parse_year_to_int)

    # Keep rows with Sex for alignment with target (target is Sex-based)
    df = df.dropna(subset=["Sex"])

    keep = ["Year", "Sex", "16 and Over", "16-24", "25-34", "35-49", "50-59", "60 and Over"]
    df = df[keep].copy()

    # Convert to numeric
    for c in keep[2:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.rename(columns={
        "16 and Over": "smoke_prev_16plus",
        "16-24": "smoke_prev_16_24",
        "25-34": "smoke_prev_25_34",
        "35-49": "smoke_prev_35_49",
        "50-59": "smoke_prev_50_59",
        "60 and Over": "smoke_prev_60plus",
    })
    return df


def build_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    df = metrics.copy()
    df["Year"] = df["Year"].apply(parse_year_to_int)

    # To numeric except Year
    for c in df.columns:
        if c != "Year":
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.rename(columns={
        "Affordability of Tobacco Index": "affordability_index",
        "Expenditure on Tobacco as a Percentage of Expenditure": "tobacco_exp_pct",
    })
    return df


def build_prescriptions(presc: pd.DataFrame) -> pd.DataFrame:
    df = presc.copy()
    df["Year"] = df["Year"].apply(parse_year_to_int)

    for c in df.columns:
        if c != "Year":
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.rename(columns={
        "All Pharmacotherapy Prescriptions": "rx_all",
        "Nicotine Replacement Therapy (NRT) Prescriptions": "rx_nrt",
        "Bupropion (Zyban) Prescriptions": "rx_bupropion",
        "Varenicline (Champix) Prescriptions": "rx_varenicline",
        "Net Ingredient Cost of All Pharmacotherapies": "rx_cost_all",
    })
    # Summaries can be added if you need one combined feature
    return df


def build_admissions_feature(adm: pd.DataFrame) -> pd.DataFrame:
    if "Year" not in adm.columns or "Metric" not in adm.columns:
        adm.columns = ["Year", "ICD10 Code", "ICD10 Diagnosis", "Diagnosis Type", "Metric", "Sex", "Value"]

    df = adm.copy()
    df["Year"] = df["Year"].apply(parse_year_to_int)
    df["Value"] = coerce_numeric(df["Value"])

    # One broad feature: attributable number for "All admissions"
    df = df[
        (df["Metric"] == "Attributable number") &
        (df["ICD10 Diagnosis"] == "All admissions")
    ][["Year", "Sex", "Value"]].dropna()

    df = df.rename(columns={"Value": "attrib_admissions"})
    return df


def main() -> None:
    raw = PATHS.data_raw

    smokers = read_csv(raw / DATA_FILES.smokers)
    fatalities = read_csv(raw / DATA_FILES.fatalities)
    metrics = read_csv(raw / DATA_FILES.metrics)
    prescriptions = read_csv(raw / DATA_FILES.prescriptions)

    target = build_target_from_fatalities(fatalities)
    s = build_smokers(smokers)
    m = build_metrics(metrics)
    p = build_prescriptions(prescriptions)

    df = target.merge(s, on=["Year", "Sex"], how="left")
    df = df.merge(m, on="Year", how="left")
    df = df.merge(p, on="Year", how="left")

    if SETTINGS.use_admissions_feature:
        admissions = read_csv(raw / DATA_FILES.admissions)
        a = build_admissions_feature(admissions)
        df = df.merge(a, on=["Year", "Sex"], how="left")

    # Create binary label (for classification)
    df["high_mortality"] = make_label_median_by_sex(df, target_col="attrib_deaths", sex_col="Sex")

    # Minimal NA handling to ensure we can train quickly
    df = df.dropna(subset=["smoke_prev_16plus"])
    # affordability_index may be NaN pre-1980 rows; keep if mostly present
    # Optional: df = df.dropna(subset=["affordability_index"])

    out_path = PATHS.data_processed / PROCESSED_FILES.final_dataset
    write_csv(df, out_path, index=False)
    print(f"Saved: {out_path} | shape={df.shape}")


if __name__ == "__main__":
    main()
