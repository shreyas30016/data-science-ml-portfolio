"""
Project 05: Streamlit Interactive ML Web App (with Custom HTML & CSS)
---------------------------------------------------------------------
Deploys the trained Scikit-Learn models from Project 04 into a polished,
styled interactive web application using Streamlit, joblib, and custom CSS:
- Tab 1: Titanic Survival Classifier (real-time probability + styled result card)
- Tab 2: House Price Predictor (real-time price estimate + confidence range card)
- Tab 3: Model Evaluation (metrics tables & high-res plots)
"""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
LOCAL_MODELS_DIR = BASE_DIR / "models"
FALLBACK_MODELS_DIR = BASE_DIR.parent / "project_04_ml_classifier" / "outputs"


CUSTOM_CSS = """
<style>
  .block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1180px;
  }
  .ml-hero {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 58%, #0f766e 100%);
    padding: 2rem 2.2rem;
    border-radius: 18px;
    color: #ffffff;
    margin-bottom: 1.5rem;
    box-shadow: 0 18px 38px -12px rgba(30, 58, 138, 0.32);
  }
  .ml-hero-badge {
    display: inline-block;
    background: rgba(255, 255, 255, 0.16);
    border: 1px solid rgba(255, 255, 255, 0.25);
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    margin-bottom: 10px;
  }
  .ml-hero h1 {
    font-size: 2rem;
    font-weight: 800;
    margin: 0 0 6px 0;
    letter-spacing: -0.02em;
    color: #ffffff;
  }
  .ml-hero p {
    margin: 0;
    color: rgba(241, 245, 249, 0.88);
    font-size: 0.98rem;
  }
  .pred-card {
    border-radius: 16px;
    padding: 1.5rem 1.6rem;
    margin-bottom: 1rem;
    border: 1px solid #e2e8f0;
    box-shadow: 0 8px 20px -10px rgba(15, 23, 42, 0.14);
  }
  .pred-card.positive {
    background: linear-gradient(135deg, #ecfdf5 0%, #f0fdfa 100%);
    border-color: #99f6e4;
  }
  .pred-card.negative {
    background: linear-gradient(135deg, #fff1f2 0%, #fef2f2 100%);
    border-color: #fecdd3;
  }
  .pred-card.price {
    background: linear-gradient(135deg, #eff6ff 0%, #eef2ff 100%);
    border-color: #bfdbfe;
  }
  .pred-label {
    font-size: 0.75rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #475569;
    margin-bottom: 4px;
  }
  .pred-value {
    font-size: 2.1rem;
    font-weight: 800;
    line-height: 1.15;
    color: #0f172a;
    margin-bottom: 6px;
  }
  .pred-sub {
    font-size: 0.9rem;
    color: #334155;
    margin: 0;
  }
  .mini-stat-row {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 12px;
    margin-top: 12px;
  }
  .mini-stat {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 12px 14px;
  }
  .mini-stat .k {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #64748b;
  }
  .mini-stat .v {
    font-size: 1.1rem;
    font-weight: 800;
    color: #0f172a;
    margin-top: 2px;
  }
  .stTabs [data-baseweb="tab-list"] {
    gap: 8px;
  }
  .stTabs [data-baseweb="tab"] {
    border-radius: 999px;
    padding: 8px 18px;
    font-weight: 600;
  }
</style>
"""


def resolve_artifact(filename: str) -> Path:
    local_path = LOCAL_MODELS_DIR / filename
    if local_path.exists():
        return local_path
    return FALLBACK_MODELS_DIR / filename


@st.cache_resource
def load_models_and_metrics():
    cls_path = resolve_artifact("survival_classifier.joblib")
    reg_path = resolve_artifact("house_price_regressor.joblib")
    metrics_path = resolve_artifact("evaluation_metrics.json")

    if not cls_path.exists() or not reg_path.exists():
        raise FileNotFoundError(
            "Trained model files not found. Please run `py project_04_ml_classifier/ml_classifier.py` first."
        )

    cls_model = joblib.load(cls_path)
    reg_model = joblib.load(reg_path)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    return cls_model, reg_model, metrics


st.set_page_config(
    page_title="ML Portfolio Studio",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

st.markdown(
    """
    <div class="ml-hero">
      <div class="ml-hero-badge">Project 05 • Interactive ML Deployment</div>
      <h1>Interactive Machine Learning Web App</h1>
      <p>Live Scikit-Learn models loaded via <code>joblib</code> — adjust sliders to inspect real-time survival probabilities and house price estimates.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    cls_model, reg_model, metrics = load_models_and_metrics()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

with st.sidebar:
    st.header("Portfolio Studio")
    st.markdown(
        """
        Serving two supervised ML models trained in **Project 04**:
        - **Classification:** Titanic Survival Predictor
        - **Regression:** House Price Estimator
        """
    )
    if metrics:
        cls_best = metrics["classification"]["best_model"]
        cls_acc = metrics["classification"]["models"][cls_best]["accuracy"]
        reg_best = metrics["regression"]["best_model"]
        reg_r2 = metrics["regression"]["models"][reg_best]["r2"]
        st.divider()
        st.subheader("Loaded Models")
        st.metric("Survival Classifier", cls_best, f"Acc: {cls_acc*100:.1f}%")
        st.metric("House Price Regressor", reg_best, f"R²: {reg_r2:.3f}")

tab_cls, tab_reg, tab_eval = st.tabs(
    ["Titanic Survival Classifier", "House Price Predictor", "Model Evaluation"]
)

# ---------------------------------------------------------------------------
# TAB 1: Titanic Survival Classifier
# ---------------------------------------------------------------------------
with tab_cls:
    st.subheader("Predict Passenger Survival Probability")
    col1, col2 = st.columns([1.2, 1], gap="large")

    with col1:
        c1, c2 = st.columns(2)
        with c1:
            pclass = st.selectbox(
                "Passenger Class",
                [1, 2, 3],
                index=0,
                format_func=lambda x: f"{x}st Class" if x == 1 else (f"{x}nd Class" if x == 2 else "3rd Class"),
            )
            sex = st.selectbox("Sex", ["female", "male"], format_func=str.title)
            age = st.slider("Age (years)", min_value=1, max_value=80, value=28)
            embarked = st.selectbox(
                "Port of Embarkation",
                ["S", "C", "Q"],
                format_func=lambda x: {"S": "Southampton (S)", "C": "Cherbourg (C)", "Q": "Queenstown (Q)"}[x],
            )
        with c2:
            sibsp = st.slider("Siblings / Spouses Aboard", min_value=0, max_value=8, value=0)
            parch = st.slider("Parents / Children Aboard", min_value=0, max_value=6, value=0)
            fare = st.slider("Ticket Fare (GBP)", min_value=0.0, max_value=250.0, value=50.0, step=2.5)

        family_size = sibsp + parch + 1
        is_alone = int(family_size == 1)

        input_df = pd.DataFrame(
            [
                {
                    "pclass": pclass,
                    "sex": sex,
                    "age": float(age),
                    "sibsp": sibsp,
                    "parch": parch,
                    "fare": float(fare),
                    "embarked": embarked,
                    "family_size": family_size,
                    "is_alone": is_alone,
                }
            ]
        )

    with col2:
        pred = int(cls_model.predict(input_df)[0])
        proba = float(cls_model.predict_proba(input_df)[0][1])

        card_cls = "positive" if pred == 1 else "negative"
        verdict = "Likely to Survive" if pred == 1 else "Unlikely to Survive"
        st.markdown(
            f"""
            <div class="pred-card {card_cls}">
              <div class="pred-label">Real-Time Classification</div>
              <div class="pred-value">{verdict}</div>
              <p class="pred-sub">Predicted survival probability: <strong>{proba*100:.1f}%</strong></p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(proba, text=f"Survival Probability: {proba*100:.1f}%")
        st.markdown(
            f"""
            <div class="mini-stat-row">
              <div class="mini-stat">
                <div class="k">Family Size</div>
                <div class="v">{family_size}</div>
              </div>
              <div class="mini-stat">
                <div class="k">Travel Status</div>
                <div class="v">{'Alone' if is_alone else 'With Family'}</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("View Feature Input Payload"):
            st.dataframe(input_df, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# TAB 2: House Price Predictor (Regression)
# ---------------------------------------------------------------------------
with tab_reg:
    st.subheader("Estimate Residential House Price")
    col1, col2 = st.columns([1.2, 1], gap="large")

    with col1:
        r1, r2 = st.columns(2)
        with r1:
            sqft = st.slider("Living Area (sq ft)", min_value=650, max_value=4500, value=2000, step=50)
            bedrooms = st.slider("Bedrooms", min_value=1, max_value=5, value=3)
            bathrooms = st.slider("Bathrooms", min_value=1, max_value=5, value=2)
        with r2:
            house_age = st.slider("House Age (years)", min_value=0, max_value=75, value=15)
            distance_km = st.slider("Distance to City Center (km)", min_value=0.5, max_value=35.0, value=8.0, step=0.5)
            neighborhood_score = st.slider("Neighborhood Quality Score (1–10)", min_value=1, max_value=10, value=7)

        reg_input = pd.DataFrame(
            [
                {
                    "sqft": float(sqft),
                    "bedrooms": bedrooms,
                    "bathrooms": bathrooms,
                    "house_age": house_age,
                    "distance_km": float(distance_km),
                    "neighborhood_score": neighborhood_score,
                }
            ]
        )

    with col2:
        pred_price = float(reg_model.predict(reg_input)[0])
        best_reg = metrics.get("regression", {}).get("best_model", "")
        rmse = metrics.get("regression", {}).get("models", {}).get(best_reg, {}).get("rmse", 26000.0)
        low_est = max(0, pred_price - rmse)
        high_est = pred_price + rmse

        st.markdown(
            f"""
            <div class="pred-card price">
              <div class="pred-label">Estimated Market Value</div>
              <div class="pred-value">${pred_price:,.0f}</div>
              <p class="pred-sub">Confidence band (± RMSE): <strong>${low_est:,.0f} – ${high_est:,.0f}</strong></p>
            </div>
            <div class="mini-stat-row">
              <div class="mini-stat">
                <div class="k">Price per sq ft</div>
                <div class="v">${pred_price / sqft:,.2f}</div>
              </div>
              <div class="mini-stat">
                <div class="k">Test RMSE</div>
                <div class="v">± ${rmse:,.0f}</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("View Feature Input Payload"):
            st.dataframe(reg_input, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# TAB 3: Model Evaluation Metrics
# ---------------------------------------------------------------------------
with tab_eval:
    st.subheader("Evaluation Metrics (Hold-out Test Sets)")
    if metrics:
        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("#### Classification — Titanic Survival")
            cls_tbl = pd.DataFrame(metrics["classification"]["models"]).T[
                ["accuracy", "precision", "recall", "f1", "roc_auc"]
            ]
            st.dataframe(cls_tbl.style.format("{:.4f}"), use_container_width=True)
            cm_img = resolve_artifact("01_classification_confusion_matrix.png")
            if cm_img.exists():
                st.image(str(cm_img), caption="Confusion Matrix & Classifier Comparison", use_container_width=True)

        with c_right:
            st.markdown("#### Regression — House Price Prediction")
            reg_tbl = pd.DataFrame(metrics["regression"]["models"]).T[["mse", "rmse", "mae", "r2"]]
            st.dataframe(
                reg_tbl.style.format({"mse": "{:,.0f}", "rmse": "${:,.0f}", "mae": "${:,.0f}", "r2": "{:.4f}"}),
                use_container_width=True,
            )
            reg_img = resolve_artifact("02_house_price_regression.png")
            if reg_img.exists():
                st.image(str(reg_img), caption="Actual vs Predicted & Residual Distribution", use_container_width=True)
    else:
        st.warning("Evaluation metrics JSON not found.")
