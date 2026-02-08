import sys
from pathlib import Path

# Ensure project root is on PYTHONPATH so "import src..." works
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

import numpy as np
import joblib
import pandas as pd
import streamlit as st

from src.utils.config import PATHS, MODEL_FILES, PROCESSED_FILES
from src.utils.io import read_csv


# ----------------------------
# Page config (default theme)
# ----------------------------
st.set_page_config(
    page_title="Tobacco Mortality Predictor",
    page_icon="🧠",
    layout="wide",
)

# Small optional styling (does NOT change background)
st.markdown(
    """
    <style>
      .block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
      .card {
        padding: 1rem 1.2rem;
        border-radius: 14px;
        border: 1px solid rgba(49, 51, 63, 0.2);
      }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Tobacco Use & Mortality Risk Predictor")
st.caption("Predict probability of high mortality using smoking & related indicators.")

# ----------------------------
# Load model + training schema
# ----------------------------
model = joblib.load(PATHS.models_dir / MODEL_FILES.model)
df_train = read_csv(PATHS.data_processed / PROCESSED_FILES.final_dataset)

DROP_COLS = ["high_mortality", "attrib_deaths"]
feature_cols = [c for c in df_train.columns if c not in DROP_COLS]


def build_input_row(values: dict) -> pd.DataFrame:
    """Create a single-row DataFrame with all expected columns (NaNs allowed)."""
    X = pd.DataFrame([{c: np.nan for c in feature_cols}])
    for k, v in values.items():
        if k in X.columns:
            X.loc[0, k] = v
    return X


# ----------------------------
# Sidebar controls
# ----------------------------
st.sidebar.title("Controls")
st.sidebar.caption("Adjust inputs and run prediction.")

sex = st.sidebar.selectbox("Sex", ["Male", "Female"])
year = st.sidebar.number_input("Year", min_value=2000, max_value=2030, value=2014)

st.sidebar.divider()
st.sidebar.subheader("Smoking prevalence (%)")

smoke_prev_16plus = st.sidebar.slider("16+", 0.0, 60.0, 20.0, 0.1)
smoke_prev_16_24 = st.sidebar.slider("16–24", 0.0, 80.0, 25.0, 0.1)
smoke_prev_25_34 = st.sidebar.slider("25–34", 0.0, 80.0, 25.0, 0.1)
smoke_prev_35_49 = st.sidebar.slider("35–49", 0.0, 80.0, 22.0, 0.1)
smoke_prev_50_59 = st.sidebar.slider("50–59", 0.0, 80.0, 20.0, 0.1)
smoke_prev_60plus = st.sidebar.slider("60+", 0.0, 60.0, 12.0, 0.1)

st.sidebar.divider()
st.sidebar.subheader("Economics / treatment (optional)")
affordability_index = st.sidebar.number_input("Affordability index", value=60.0)
tobacco_exp_pct = st.sidebar.number_input("Tobacco expenditure %", value=1.7)

rx_all = st.sidebar.number_input("All prescriptions", value=2000.0)
rx_nrt = st.sidebar.number_input("NRT prescriptions", value=1200.0)
rx_varenicline = st.sidebar.number_input("Varenicline prescriptions", value=700.0)
rx_cost_all = st.sidebar.number_input("Total pharm. cost", value=50000.0)

attrib_admissions = st.sidebar.number_input("Attributable admissions", value=150000.0)

st.sidebar.divider()
run = st.sidebar.button("Run prediction", use_container_width=True)


# ----------------------------
# Main layout
# ----------------------------
colA, colB = st.columns([1.2, 1.0], gap="large")

with colA:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Current scenario")
    st.write(
        "This app predicts whether a scenario belongs to the **high mortality** class "
        "based on smoking prevalence and related indicators."
    )
    st.markdown("</div>", unsafe_allow_html=True)

with colB:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Dataset snapshot")
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{len(df_train)}")
    c2.metric("Features", f"{len(feature_cols)}")
    c3.metric("Classes", f"{df_train['high_mortality'].nunique()}")
    st.markdown("</div>", unsafe_allow_html=True)

tab1, tab2 = st.tabs(["Prediction", "Input summary"])

with tab1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Prediction output")

    if run:
        values = {
            "Year": year,
            "Sex": sex,
            "smoke_prev_16plus": smoke_prev_16plus,
            "smoke_prev_16_24": smoke_prev_16_24,
            "smoke_prev_25_34": smoke_prev_25_34,
            "smoke_prev_35_49": smoke_prev_35_49,
            "smoke_prev_50_59": smoke_prev_50_59,
            "smoke_prev_60plus": smoke_prev_60plus,
            "affordability_index": affordability_index,
            "tobacco_exp_pct": tobacco_exp_pct,
            "rx_all": rx_all,
            "rx_nrt": rx_nrt,
            "rx_varenicline": rx_varenicline,
            "rx_cost_all": rx_cost_all,
            "attrib_admissions": attrib_admissions,
        }

        X = build_input_row(values)

        proba = float(model.predict_proba(X)[0, 1])
        pred = int(model.predict(X)[0])

        left, right = st.columns(2)
        left.metric("Predicted class (high_mortality)", pred)
        right.metric("Probability of high mortality", f"{proba:.3f}")

        st.progress(min(max(proba, 0.0), 1.0))

        if pred == 1:
            st.success("Model flags this as HIGH mortality class.")
        else:
            st.info("Model flags this as LOW mortality class.")
    else:
        st.info("Click **Run prediction** in the sidebar.")

    st.markdown("</div>", unsafe_allow_html=True)

with tab2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Inputs you provided")
    st.write(
        {
            "Year": year,
            "Sex": sex,
            "smoke_prev_16plus": smoke_prev_16plus,
            "smoke_prev_16_24": smoke_prev_16_24,
            "smoke_prev_25_34": smoke_prev_25_34,
            "smoke_prev_35_49": smoke_prev_35_49,
            "smoke_prev_50_59": smoke_prev_50_59,
            "smoke_prev_60plus": smoke_prev_60plus,
            "affordability_index": affordability_index,
            "tobacco_exp_pct": tobacco_exp_pct,
            "rx_all": rx_all,
            "rx_nrt": rx_nrt,
            "rx_varenicline": rx_varenicline,
            "rx_cost_all": rx_cost_all,
            "attrib_admissions": attrib_admissions,
        }
    )
    st.markdown("</div>", unsafe_allow_html=True)

st.caption("Streamlit deployment step completed. [file:1]")
