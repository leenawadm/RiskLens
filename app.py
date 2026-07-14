import streamlit as st
import pandas as pd
import numpy as np
import json
import shap
import matplotlib.pyplot as plt
from xgboost import XGBClassifier

# ----------------------------------------------------------------------------
# Page config
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="RiskLens | Credit Risk Scoring",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ----------------------------------------------------------------------------
# Theme — blue, clean
# ----------------------------------------------------------------------------
PRIMARY = "#1f4e8c"
PRIMARY_LIGHT = "#4C72B0"
BG_SOFT = "#f2f6fc"
CARD_BG = "#ffffff"
TEXT_MUTED = "#5a6b85"

st.markdown(f"""
<style>
    .stApp {{
        background-color: {BG_SOFT};
    }}
    #MainMenu, footer, header {{visibility: hidden;}}

    .rl-header {{
        background: linear-gradient(135deg, {PRIMARY} 0%, {PRIMARY_LIGHT} 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        color: white;
    }}
    .rl-header h1 {{
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
    }}
    .rl-header p {{
        margin: 0.3rem 0 0 0;
        opacity: 0.9;
        font-size: 1rem;
    }}

    .rl-card {{
        background-color: {CARD_BG};
        border-radius: 14px;
        padding: 1.5rem 1.8rem;
        border: 1px solid #e3e9f5;
        box-shadow: 0 2px 10px rgba(31, 78, 140, 0.05);
        margin-bottom: 1.2rem;
    }}
    .rl-card h3 {{
        color: {PRIMARY};
        font-size: 1.05rem;
        margin-top: 0;
        margin-bottom: 1rem;
        border-bottom: 2px solid {BG_SOFT};
        padding-bottom: 0.5rem;
    }}

    .rl-badge {{
        display: inline-block;
        padding: 0.5rem 1.4rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 1.1rem;
        letter-spacing: 0.02em;
    }}
    .rl-badge-low {{ background-color: #e3f5ea; color: #1e8449; }}
    .rl-badge-medium {{ background-color: #fdf3e3; color: #b8791a; }}
    .rl-badge-high {{ background-color: #fbe4e4; color: #c0392b; }}

    .rl-metric-label {{
        color: {TEXT_MUTED};
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.2rem;
    }}
    .rl-metric-value {{
        color: {PRIMARY};
        font-size: 2.2rem;
        font-weight: 700;
    }}

    .stButton>button {{
        background-color: {PRIMARY};
        color: white;
        border-radius: 10px;
        padding: 0.6rem 2rem;
        font-weight: 600;
        border: none;
        width: 100%;
    }}
    .stButton>button:hover {{
        background-color: {PRIMARY_LIGHT};
        color: white;
    }}

    div[data-baseweb="select"] > div, .stNumberInput input {{
        border-radius: 8px !important;
    }}
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Load artifacts
# ----------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    try:
        model = XGBClassifier()
        model.load_model("risklens_xgb_model.json")
    except Exception as e:
        raise RuntimeError(f"Failed loading risklens_xgb_model.json: {e}")

    try:
        with open("risklens_feature_columns.json") as f:
            feature_columns = json.load(f)
    except Exception as e:
        raise RuntimeError(f"Failed loading risklens_feature_columns.json: {e}")

    try:
        with open("risklens_optimal_threshold.json") as f:
            threshold = json.load(f)
    except Exception as e:
        raise RuntimeError(f"Failed loading risklens_optimal_threshold.json: {e}")

    return model, feature_columns, threshold

try:
    model, FEATURE_COLUMNS, OPTIMAL_THRESHOLD = load_artifacts()
except Exception as e:
    st.error(
        "Model artifacts not found or failed to load. Place `risklens_xgb_model.json`, "
        "`risklens_feature_columns.json`, and `risklens_optimal_threshold.json` "
        "in the same folder as this app.\n\n"
        f"Details: {e}"
    )
    st.stop()

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.markdown("""
<div class="rl-header">
    <h1>🔎 RiskLens</h1>
    <p>Explainable Credit Risk Scoring — enter an applicant's profile to get a risk score, a decision, and the reasoning behind it.</p>
</div>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Input form
# ----------------------------------------------------------------------------
left, right = st.columns([1, 1], gap="large")

with left:
    st.markdown('<div class="rl-card"><h3>Applicant Profile</h3>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        person_age = st.number_input("Age", min_value=18, max_value=100, value=30)
        person_income = st.number_input("Annual Income (RM)", min_value=1000, max_value=2_000_000, value=60000, step=1000)
        person_emp_length = st.number_input("Employment Length (years)", min_value=0.0, max_value=50.0, value=5.0, step=0.5)
        person_home_ownership = st.selectbox("Home Ownership", ["RENT", "MORTGAGE", "OWN", "OTHER"])
    with c2:
        cb_person_default_on_file = st.selectbox("Prior Default on File?", ["N", "Y"])
        cb_person_cred_hist_length = st.number_input("Credit History Length (years)", min_value=0, max_value=60, value=6)
        loan_intent = st.selectbox(
            "Loan Purpose",
            ["DEBTCONSOLIDATION", "EDUCATION", "HOMEIMPROVEMENT", "MEDICAL", "PERSONAL", "VENTURE"]
        )
        loan_grade = st.selectbox("Loan Grade", ["A", "B", "C", "D", "E", "F", "G"])
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="rl-card"><h3>Loan Details</h3>', unsafe_allow_html=True)
    c3, c4 = st.columns(2)
    with c3:
        loan_amnt = st.number_input("Loan Amount (RM)", min_value=500, max_value=500_000, value=10000, step=500)
    with c4:
        loan_int_rate = st.number_input("Interest Rate (%)", min_value=1.0, max_value=40.0, value=11.0, step=0.1)
    st.markdown('</div>', unsafe_allow_html=True)

    assess = st.button("Assess Risk", use_container_width=True)

# ----------------------------------------------------------------------------
# Build model input row matching training-time preprocessing
# ----------------------------------------------------------------------------
def build_input_row():
    raw = pd.DataFrame([{
        "person_age": person_age,
        "person_income": person_income,
        "person_home_ownership": person_home_ownership,
        "person_emp_length": person_emp_length,
        "loan_intent": loan_intent,
        "loan_grade": loan_grade,
        "loan_amnt": loan_amnt,
        "loan_int_rate": loan_int_rate,
        "loan_percent_income": round(loan_amnt / person_income, 4),
        "cb_person_default_on_file": cb_person_default_on_file,
        "cb_person_cred_hist_length": cb_person_cred_hist_length,
    }])

    raw["income_to_loan_ratio"] = raw["person_income"] / (raw["loan_amnt"] + 1)
    raw["credit_history_to_age_ratio"] = raw["cb_person_cred_hist_length"] / raw["person_age"]

    cat_cols = ["person_home_ownership", "loan_intent", "loan_grade", "cb_person_default_on_file"]
    encoded = pd.get_dummies(raw, columns=cat_cols)

    # Align to the exact feature set/order the model was trained on
    encoded = encoded.reindex(columns=FEATURE_COLUMNS, fill_value=0)
    return encoded

def risk_tier(proba, threshold):
    if proba < threshold * 0.5:
        return "LOW", "rl-badge-low"
    elif proba < threshold:
        return "MEDIUM", "rl-badge-medium"
    else:
        return "HIGH", "rl-badge-high"

# ----------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------
with right:
    if assess:
        X_input = build_input_row()
        proba = float(model.predict_proba(X_input)[:, 1][0])
        tier, badge_class = risk_tier(proba, OPTIMAL_THRESHOLD)
        decision = "APPROVE" if proba < OPTIMAL_THRESHOLD else "REJECT"
        decision_color = "#1e8449" if decision == "APPROVE" else "#c0392b"

        st.markdown('<div class="rl-card"><h3>Risk Assessment</h3>', unsafe_allow_html=True)

        m1, m2 = st.columns(2)
        with m1:
            st.markdown('<div class="rl-metric-label">Default Probability</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="rl-metric-value">{proba*100:.1f}%</div>', unsafe_allow_html=True)
        with m2:
            st.markdown('<div class="rl-metric-label">Risk Tier</div>', unsafe_allow_html=True)
            st.markdown(f'<span class="rl-badge {badge_class}">{tier}</span>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            f'<div style="font-size:1.1rem;">Recommendation: '
            f'<span style="color:{decision_color}; font-weight:800;">{decision}</span>'
            f'<span style="color:{TEXT_MUTED}; font-size:0.9rem;"> '
            f'(decision threshold optimized for portfolio profit: {OPTIMAL_THRESHOLD:.2f})</span></div>',
            unsafe_allow_html=True
        )
        st.markdown('</div>', unsafe_allow_html=True)

        # ---- SHAP explanation ----
        st.markdown('<div class="rl-card"><h3>Why this decision — SHAP explanation</h3>', unsafe_allow_html=True)
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_input)

        fig, ax = plt.subplots(figsize=(8, 4.5))
        shap.plots.waterfall(
            shap.Explanation(
                values=shap_values[0],
                base_values=explainer.expected_value,
                data=X_input.iloc[0],
                feature_names=X_input.columns.tolist(),
            ),
            show=False,
            max_display=8,
        )
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        st.caption("Red bars push risk higher, blue bars push risk lower. Bar size = strength of that factor's influence on this specific applicant's score.")
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.markdown(
            '<div class="rl-card" style="text-align:center; padding:3rem 1.5rem; color:#5a6b85;">'
            'Fill in the applicant profile and click <b>Assess Risk</b> to see the score, decision, and explanation.'
            '</div>',
            unsafe_allow_html=True
        )

st.markdown(
    f'<div style="text-align:center; color:{TEXT_MUTED}; font-size:0.8rem; margin-top:2rem;">'
    'RiskLens — Explainable Credit Risk Scoring System · Built with XGBoost + SHAP'
    '</div>',
    unsafe_allow_html=True
)
