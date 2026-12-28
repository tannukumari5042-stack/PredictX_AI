from pathlib import Path
from datetime import datetime
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import xgboost as xgb

# ============================================================
# PredictX AI | Industrial Intelligence
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_JSON = BASE_DIR / "predictx_ai_model.json"
MODEL_META = BASE_DIR / "predictx_ai_metadata.json"
MODEL_PKL = BASE_DIR / "predictx_ai_model.pkl"
DATASET_PATH = BASE_DIR / "ai4i2020.csv"

st.set_page_config(
    page_title="PredictX AI | Industrial Intelligence",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------- Styling -------------------------
st.markdown("""
<style>
.stApp { background: #0b1018; color: #edf3fb; }
[data-testid="stSidebar"] { background: #121b28; border-right: 1px solid #26364a; }
.block-container { padding-top: 1.8rem; padding-bottom: 2rem; max-width: 1500px; }
.hero {
  padding: 1.35rem 1.6rem; border: 1px solid #263c55; border-radius: 18px;
  background: linear-gradient(115deg, #14263b 0%, #101923 65%, #172b3e 100%);
  margin-bottom: 1.2rem;
}
.hero h1 { color: #72b7ff; font-size: 2.35rem; margin: 0; }
.hero p { color: #bdcadd; margin: .35rem 0 0 0; font-size: 1rem; }
.section-note { color: #9eafc4; font-size: .9rem; }
div[data-testid="stMetric"] {
  background: #131e2c; border: 1px solid #293b50; padding: 14px;
  border-radius: 13px;
}
div[data-testid="stMetricLabel"] { color: #a9bbcf; }
.stButton button[kind="primary"] {
  background: #1677d2; border: 0; border-radius: 9px; font-weight: 650;
}
</style>
""", unsafe_allow_html=True)

# ------------------------- Model loading -------------------------
@st.cache_resource(show_spinner="Loading the trained XGBoost model...")
def load_model():
    """Load portable XGBoost JSON + metadata, or legacy joblib artifact."""
    if MODEL_JSON.exists():
        model = xgb.XGBClassifier()
        model.load_model(str(MODEL_JSON))
        metadata = {}
        if MODEL_META.exists():
            with MODEL_META.open("r", encoding="utf-8") as f:
                metadata = json.load(f)

        features = model.get_booster().feature_names
        if not features:
            features = metadata.get("features")
        if not features:
            raise ValueError(
                "Feature names are missing. Add the original feature list "
                "to predictx_ai_metadata.json."
            )
        threshold = float(metadata.get("threshold", 0.5))
        return model, threshold, list(features), "XGBoost JSON"

    if MODEL_PKL.exists():
        artifact = joblib.load(MODEL_PKL)
        if isinstance(artifact, dict) and "model" in artifact:
            model = artifact["model"]
            threshold = float(artifact.get("threshold", 0.5))
            features = model.get_booster().feature_names
            if not features:
                features = artifact.get("features")
            if not features:
                raise ValueError("The model artifact does not contain feature names.")
            return model, threshold, list(features), "Joblib PKL"
        raise ValueError(
            "The PKL file was loaded, but it is not the expected dictionary "
            "containing 'model', 'threshold' and optionally 'features'."
        )

    raise FileNotFoundError(
        "No model found. Add predictx_ai_model.json and "
        "predictx_ai_metadata.json to the same folder as app.py."
    )

try:
    model, threshold, features, model_format = load_model()
except Exception as exc:
    st.error("The trained model could not be loaded.")
    st.code(str(exc))
    st.info(
        "Recommended fix: export the trained XGBoost model from Colab as "
        "predictx_ai_model.json and add predictx_ai_metadata.json. "
        "See the export instructions provided with this app."
    )
    st.stop()

# ------------------------- Dataset loading -------------------------
@st.cache_data
def load_dataset():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH.name}")

    errors = []
    for encoding in ("utf-8-sig", "cp1252", "latin1"):
        try:
            data = pd.read_csv(DATASET_PATH, encoding=encoding, compression="infer")
            data.columns = [str(c).strip() for c in data.columns]
            return data
        except (UnicodeDecodeError, pd.errors.ParserError, OSError, ValueError) as exc:
            errors.append(f"{encoding}: {exc}")

    raise ValueError("Could not read the dataset. " + " | ".join(errors))

try:
    df = load_dataset()
    dataset_error = None
except Exception as exc:
    df = None
    dataset_error = str(exc)

# ------------------------- Helpers -------------------------
def normalize_name(name):
    return "".join(ch.lower() for ch in str(name) if ch.isalnum())

def make_input(air_temp, process_temp, speed, torque, wear, machine_type):
    values = {
        "airtemperaturek": air_temp,
        "processtemperaturek": process_temp,
        "rotationalspeedrpm": speed,
        "torquenm": torque,
        "toolwearmin": wear,
        "typel": int(machine_type == "L"),
        "typem": int(machine_type == "M"),
        "typeh": int(machine_type == "H"),
    }
    row = []
    for feature in features:
        key = normalize_name(feature)
        if key not in values:
            raise ValueError(f"Unrecognized model feature: {feature}")
        row.append(values[key])
    return pd.DataFrame([row], columns=features)

def failure_probability(input_df):
    probabilities = model.predict_proba(input_df)
    if probabilities.ndim != 2 or probabilities.shape[1] < 2:
        raise ValueError("The loaded model does not provide two-class probabilities.")
    return float(probabilities[0, 1])

def chart_layout(fig, height=360):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1018",
        plot_bgcolor="#111c29",
        font=dict(color="#e6edf7"),
        height=height,
        margin=dict(l=20, r=20, t=55, b=25),
    )
    return fig

# ------------------------- Session state -------------------------
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []
history = st.session_state.prediction_history

# ------------------------- Sidebar -------------------------
st.sidebar.markdown("## 🏭 PredictX AI")
st.sidebar.caption("Industrial Intelligence Platform")
st.sidebar.divider()
page = st.sidebar.radio(
    "NAVIGATION",
    ["Dashboard", "Machine Prediction", "Prediction History", "About Project"],
)
st.sidebar.divider()
st.sidebar.markdown("### Model status")
st.sidebar.success("XGBoost model loaded")
st.sidebar.caption(f"Format: {model_format}")
st.sidebar.write(f"Features: **{len(features)}**")
st.sidebar.write(f"Decision threshold: **{threshold:.4f}**")
st.sidebar.caption("Predictions are estimates, not safety guarantees.")

# ------------------------- Header -------------------------
st.markdown("""
<div class="hero">
  <h1>🏭 PredictX AI</h1>
  <p>AI-powered machine failure prediction and predictive maintenance dashboard</p>
</div>
""", unsafe_allow_html=True)

# ============================================================
# DASHBOARD
# ============================================================
if page == "Dashboard":
    st.header("📊 Machine Health Dashboard")
    if df is None:
        st.warning("Dataset analytics are unavailable.")
        st.caption(dataset_error)
    elif "Machine failure" not in df.columns:
        st.warning("Dataset loaded, but the 'Machine failure' column was not found.")
        st.caption("Check that ai4i2020.csv is the expected AI4I 2020 dataset.")
    else:
        total = len(df)
        failures = int(pd.to_numeric(df["Machine failure"], errors="coerce").fillna(0).sum())
        healthy = total - failures
        rate = (failures / total * 100) if total else 0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Dataset records", f"{total:,}")
        c2.metric("Healthy records", f"{healthy:,}")
        c3.metric("Failure records", f"{failures:,}")
        c4.metric("Dataset failure rate", f"{rate:.2f}%")

        st.caption("These figures describe the uploaded historical dataset, not live factory equipment.")
        left, right = st.columns(2)
        with left:
            status_df = pd.DataFrame({
                "Machine status": ["Healthy", "Failure"],
                "Records": [healthy, failures],
            })
            fig = px.pie(status_df, names="Machine status", values="Records",
                         hole=0.58, title="Historical failure distribution")
            st.plotly_chart(chart_layout(fig), use_container_width=True)
        with right:
            numeric_sensors = [
                "Air temperature [K]", "Process temperature [K]",
                "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]",
            ]
            available = [c for c in numeric_sensors if c in df.columns]
            if available:
                sensor = st.selectbox("Explore a sensor", available)
                fig = px.histogram(df, x=sensor, nbins=35, title=f"Distribution: {sensor}")
                st.plotly_chart(chart_layout(fig), use_container_width=True)
            else:
                st.info("Expected sensor columns were not found in the dataset.")

    st.divider()
    st.subheader("🔎 Prediction activity in this session")
    total_predictions = len(history)
    failure_predictions = sum(r["Prediction"] == "Failure Risk" for r in history)
    normal_predictions = total_predictions - failure_predictions
    a, b, c = st.columns(3)
    a.metric("Predictions made", total_predictions)
    b.metric("Flagged as failure risk", failure_predictions)
    c.metric("No failure predicted", normal_predictions)

    if history:
        latest = history[-1]
        st.subheader("Latest prediction")
        x, y = st.columns(2)
        x.metric("Estimated failure probability", f'{latest["Failure Probability (%)"]:.2f}%')
        y.metric("Model classification", latest["Prediction"])
        if latest["Prediction"] == "Failure Risk":
            st.warning("The model flagged this reading. Arrange an appropriate inspection.")
        else:
            st.success("The model did not flag this reading at the configured threshold.")
        trend = pd.DataFrame(history)
        fig = px.line(trend, x="Prediction Number", y="Failure Probability (%)",
                      markers=True, title="Prediction probability trend")
        st.plotly_chart(chart_layout(fig), use_container_width=True)
    else:
        st.info("No predictions yet. Open Machine Prediction to test a set of readings.")

# ============================================================
# MACHINE PREDICTION
# ============================================================
elif page == "Machine Prediction":
    st.header("🔮 Machine Failure Prediction")
    st.markdown('<p class="section-note">Enter sensor readings to estimate the probability of machine failure.</p>',
                unsafe_allow_html=True)

    with st.form("prediction_form"):
        st.subheader("Machine sensor readings")
        col1, col2 = st.columns(2)
        with col1:
            air_temp = st.number_input("Air temperature (K)", 250.0, 350.0, 300.0, 0.1)
            process_temp = st.number_input("Process temperature (K)", 250.0, 400.0, 310.0, 0.1)
            speed = st.number_input("Rotational speed (rpm)", 0, 5000, 1500, 10)
        with col2:
            torque = st.number_input("Torque (Nm)", 0.0, 150.0, 40.0, 0.5)
            wear = st.number_input("Tool wear (minutes)", 0, 300, 100, 1)
            machine_type = st.selectbox("Machine type", ["L", "M", "H"])
        submitted = st.form_submit_button("🚀 Predict machine failure", type="primary", use_container_width=True)

    if submitted:
        if process_temp < air_temp:
            st.warning("Process temperature is lower than air temperature. Please verify the readings.")
        try:
            input_df = make_input(air_temp, process_temp, speed, torque, wear, machine_type)
            probability = failure_probability(input_df)
            flagged = probability >= threshold
            label = "Failure Risk" if flagged else "No Failure Predicted"

            record = {
                "Prediction Number": len(history) + 1,
                "Date & Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Air Temperature": air_temp,
                "Process Temperature": process_temp,
                "Rotational Speed": speed,
                "Torque": torque,
                "Tool Wear": wear,
                "Machine Type": machine_type,
                "Failure Probability (%)": probability * 100,
                "Prediction": label,
            }
            st.session_state.prediction_history.append(record)
            history = st.session_state.prediction_history

            st.divider()
            st.subheader("📋 Prediction result")
            r1, r2 = st.columns(2)
            r1.metric("Estimated failure probability", f"{probability * 100:.2f}%")
            r2.metric("Decision threshold", f"{threshold:.4f}")
            st.progress(float(np.clip(probability, 0, 1)))

            if flagged:
                st.error("⚠️ Potential failure risk flagged by the model.")
                st.warning("Consider inspecting the machine and following your maintenance procedure.")
            else:
                st.success("✅ No failure predicted at the configured threshold.")
                st.info("Continue routine monitoring and scheduled maintenance.")

            with st.expander("View the exact model input"):
                st.dataframe(input_df, use_container_width=True, hide_index=True)

            st.subheader("🧠 Explainable AI — SHAP")
            try:
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(input_df)
                if isinstance(shap_values, list):
                    shap_values = shap_values[-1]
                shap_values = np.asarray(shap_values)
                if shap_values.ndim == 3:
                    shap_values = shap_values[:, :, -1]
                shap_values = shap_values.reshape(-1)
                if len(shap_values) != len(features):
                    raise ValueError("SHAP output does not match the model feature count.")
                explanation = pd.DataFrame({"Feature": features, "SHAP impact": shap_values})
                explanation["Absolute impact"] = explanation["SHAP impact"].abs()
                explanation = explanation.sort_values("Absolute impact", ascending=True)
                fig = px.bar(explanation, x="SHAP impact", y="Feature", orientation="h",
                             title="Feature contribution for this prediction")
                st.plotly_chart(chart_layout(fig, height=420), use_container_width=True)
                st.caption("SHAP values explain contribution to the model output; they are not causal effects.")
            except Exception as shap_exc:
                st.info(f"Prediction succeeded, but SHAP could not be displayed: {shap_exc}")

            st.success("Prediction saved to this browser session's history.")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

# ============================================================
# HISTORY
# ============================================================
elif page == "Prediction History":
    st.header("📜 Prediction History")
    if history:
        history_df = pd.DataFrame(history)
        st.dataframe(history_df, use_container_width=True, hide_index=True)
        csv_bytes = history_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "📥 Download prediction history (CSV)",
            data=csv_bytes,
            file_name="PredictX_AI_Prediction_History.csv",
            mime="text/csv",
        )
        if st.button("Clear session history"):
            st.session_state.prediction_history = []
            st.rerun()
        st.caption("History is stored in Streamlit session state and is cleared when the session/runtime resets.")
    else:
        st.info("No prediction records yet. Make a prediction to populate this page.")

# ============================================================
# ABOUT
# ============================================================
elif page == "About Project":
    st.header("ℹ️ About PredictX AI")
    st.markdown("""
### Project overview
PredictX AI is an AI-powered predictive maintenance prototype that estimates the likelihood
of machine failure from operating sensor measurements.

### Objectives
- Estimate potential machine failure from sensor readings.
- Explore historical machine operating data.
- Support preventive maintenance planning.
- Explain model output using SHAP.

### Technology stack
| Technology | Purpose |
|---|---|
| Python | Application programming |
| Pandas / NumPy | Data handling and numerical operations |
| XGBoost | Machine-failure classification |
| SHAP | Model-output explanation |
| Streamlit | Interactive web application |
| Plotly | Interactive charts |

### Dataset
AI4I 2020 Predictive Maintenance Dataset.

### Input parameters
Air temperature, process temperature, rotational speed, torque, tool wear and machine type.

### Important limitation
This is a prototype using a trained model and historical dataset. It does not connect to live industrial
sensors. Predictions are decision-support estimates and must not replace qualified inspection,
manufacturer guidance or established safety procedures.
""")

# ------------------------- Footer -------------------------
st.divider()
st.caption("PredictX AI | AI-powered predictive maintenance prototype | Python • XGBoost • Streamlit")
