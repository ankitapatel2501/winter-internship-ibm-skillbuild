"""Streamlit web interface for the PyTorch Heart Disease Deep Learning classifier."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import altair as alt
import pandas as pd
import streamlit as st

from data_pipeline import RAW_FEATURE_COLUMNS, load_and_clean_dataset
from predict import load_model_bundle, predict_dataframe

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
DATASET_PATH = BASE_DIR / "heart_disease.csv"

CP_LABELS = {
    0: "0 — Typical Angina",
    1: "1 — Atypical Angina",
    2: "2 — Non-Anginal Pain",
    3: "3 — Asymptomatic",
}
RESTECG_LABELS = {
    0: "0 — Normal",
    1: "1 — ST-T Wave Abnormality",
    2: "2 — Left Ventricular Hypertrophy",
}
SLOPE_LABELS = {
    0: "0 — Upsloping",
    1: "1 — Flat",
    2: "2 — Downsloping",
}
CA_LABELS = {
    0: "0 vessels",
    1: "1 vessel",
    2: "2 vessels",
    3: "3 vessels",
    4: "4 — Missing / Unknown",
}
THAL_LABELS = {
    1: "1 — Normal",
    2: "2 — Fixed Defect",
    3: "3 — Reversible Defect",
    0: "0 — Missing / Unknown",
}

PRESET_PROFILES: Dict[str, Dict[str, Any]] = {
    "Low Risk Sample": {
        "age": 41,
        "sex": 0,
        "cp": 1,
        "trestbps": 120,
        "chol": 204,
        "fbs": 0,
        "restecg": 0,
        "thalach": 172,
        "exang": 0,
        "oldpeak": 0.2,
        "slope": 2,
        "ca": 0,
        "thal": 2,
    },
    "High Risk Sample": {
        "age": 62,
        "sex": 1,
        "cp": 0,
        "trestbps": 160,
        "chol": 286,
        "fbs": 1,
        "restecg": 0,
        "thalach": 108,
        "exang": 1,
        "oldpeak": 2.6,
        "slope": 1,
        "ca": 3,
        "thal": 3,
    },
    "Missing Markers (ca=4, thal=0)": {
        "age": 52,
        "sex": 1,
        "cp": 2,
        "trestbps": 138,
        "chol": 223,
        "fbs": 0,
        "restecg": 1,
        "thalach": 169,
        "exang": 0,
        "oldpeak": 0.0,
        "slope": 2,
        "ca": 4,
        "thal": 0,
    },
}

st.set_page_config(
    page_title="Heart Disease Risk Predictor | PyTorch DL",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def apply_preset(preset_name: str) -> None:
    profile = PRESET_PROFILES[preset_name]
    st.session_state.patient_inputs = dict(profile)
    for field, val in profile.items():
        st.session_state[f"inp_{field}"] = float(val) if field == "oldpeak" else int(val)


def init_state() -> None:
    if "theme" not in st.session_state:
        st.session_state.theme = "light"
    if "patient_inputs" not in st.session_state:
        apply_preset("High Risk Sample")


def toggle_theme() -> None:
    st.session_state.theme = "dark" if st.session_state.theme == "light" else "light"


def inject_css(is_dark: bool) -> None:
    bg = "#09090b" if is_dark else "#ffffff"
    bg_subtle = "#111114" if is_dark else "#f8fafc"
    card = "#141418" if is_dark else "#ffffff"
    border = "#27272a" if is_dark else "#e4e4e7"
    border_subtle = "#1f1f23" if is_dark else "#f1f5f9"
    text = "#fafafa" if is_dark else "#09090b"
    text_muted = "#a1a1aa" if is_dark else "#71717a"
    accent = "#3b82f6" if is_dark else "#2563eb"
    green = "#22c55e" if is_dark else "#16a34a"
    green_bg = "rgba(34,197,94,0.14)" if is_dark else "rgba(22,163,74,0.08)"
    red = "#ef4444" if is_dark else "#dc2626"
    red_bg = "rgba(239,68,68,0.14)" if is_dark else "rgba(220,38,38,0.08)"
    amber = "#f59e0b" if is_dark else "#d97706"
    amber_bg = "rgba(245,158,11,0.14)" if is_dark else "rgba(217,119,6,0.08)"
    shadow = "none" if is_dark else "0 1px 3px rgba(0,0,0,0.04), 0 1px 2px rgba(0,0,0,0.03)"

    st.markdown(
        f"""
        <style>
        :root {{
            --bg: {bg};
            --bg-subtle: {bg_subtle};
            --card: {card};
            --border: {border};
            --border-subtle: {border_subtle};
            --text: {text};
            --text-muted: {text_muted};
            --accent: {accent};
            --green: {green};
            --green-bg: {green_bg};
            --red: {red};
            --red-bg: {red_bg};
            --amber: {amber};
            --amber-bg: {amber_bg};
            --shadow: {shadow};
            --radius: 10px;
        }}
        header[data-testid="stHeader"], #MainMenu, footer, [data-testid="stToolbar"],
        [data-testid="stDecoration"], [data-testid="stStatusWidget"], .stDeployButton {{
            display: none !important;
        }}
        html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"],
        .main, .block-container, section[data-testid="stMain"] {{
            background-color: var(--bg) !important;
            color: var(--text) !important;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
        }}
        .block-container {{
            padding: 1.75rem 2.25rem 3rem !important;
            max-width: 1320px !important;
        }}
        h1, h2, h3, h4, p, label, span, div {{
            color: var(--text);
        }}
        .brand-title {{
            font-size: 1.55rem;
            font-weight: 700;
            letter-spacing: -0.025em;
            margin: 0;
            color: var(--text);
        }}
        .brand-subtitle {{
            font-size: 0.88rem;
            color: var(--text-muted);
            margin-top: 0.2rem;
        }}
        .metric-card {{
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: var(--radius);
            padding: 1.15rem 1.3rem;
            box-shadow: var(--shadow);
        }}
        .metric-label {{
            font-size: 0.78rem;
            color: var(--text-muted);
            font-weight: 500;
        }}
        .metric-value {{
            font-size: 1.65rem;
            font-weight: 700;
            color: var(--text);
            letter-spacing: -0.02em;
            margin-top: 0.15rem;
        }}
        .metric-delta {{
            font-size: 0.74rem;
            font-weight: 500;
            margin-top: 0.4rem;
            padding: 2px 8px;
            border-radius: 6px;
            display: inline-block;
        }}
        .delta-up {{ color: var(--green); background: var(--green-bg); }}
        .delta-down {{ color: var(--red); background: var(--red-bg); }}
        .delta-warn {{ color: var(--amber); background: var(--amber-bg); }}
        .panel-card {{
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: var(--radius);
            padding: 1.25rem 1.35rem;
            box-shadow: var(--shadow);
            margin-bottom: 1rem;
        }}
        .panel-title {{
            font-size: 0.92rem;
            font-weight: 600;
            color: var(--text);
            margin-bottom: 0.2rem;
        }}
        .panel-subtitle {{
            font-size: 0.78rem;
            color: var(--text-muted);
            margin-bottom: 0.85rem;
        }}
        .risk-banner {{
            border-radius: var(--radius);
            padding: 1.15rem 1.35rem;
            border: 1px solid var(--border);
            background: var(--bg-subtle);
            margin-bottom: 1rem;
        }}
        .badge {{
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
        }}
        .badge-green {{ color: var(--green); background: var(--green-bg); }}
        .badge-red {{ color: var(--red); background: var(--red-bg); }}
        .badge-amber {{ color: var(--amber); background: var(--amber-bg); }}
        .data-table {{
            width: 100%;
            border-collapse: separate;
            border-spacing: 0;
            font-size: 0.82rem;
        }}
        .data-table th {{
            text-align: left;
            padding: 0.6rem 0.75rem;
            color: var(--text-muted);
            font-weight: 600;
            font-size: 0.73rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            border-bottom: 1px solid var(--border);
        }}
        .data-table td {{
            padding: 0.6rem 0.75rem;
            color: var(--text);
            border-bottom: 1px solid var(--border-subtle);
        }}
        .data-table tr:last-child td {{ border-bottom: none; }}
        button[data-baseweb="tab"] {{
            background: transparent !important;
            color: var(--text-muted) !important;
            font-size: 0.86rem !important;
            font-weight: 500 !important;
            padding: 0.5rem 1rem !important;
            border: 1px solid transparent !important;
            border-radius: 7px !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: var(--text) !important;
            background: var(--card) !important;
            border-color: var(--border) !important;
        }}
        [data-baseweb="tab-highlight"], [data-baseweb="tab-border"] {{
            display: none !important;
        }}
        [data-baseweb="tab-list"] {{
            gap: 4px !important;
            background: var(--bg-subtle) !important;
            border: 1px solid var(--border) !important;
            border-radius: 10px !important;
            padding: 4px;
            margin-bottom: 1rem;
        }}
        div.stButton > button {{
            background: var(--card) !important;
            color: var(--text) !important;
            border: 1px solid var(--border) !important;
            border-radius: 8px !important;
            transition: border-color 0.15s ease, background 0.15s ease;
        }}
        div.stButton > button:hover {{
            border-color: var(--accent) !important;
        }}
        [data-baseweb="select"] > div,
        [data-baseweb="input"] > div,
        input, select {{
            background-color: var(--card) !important;
            color: var(--text) !important;
            border-color: var(--border) !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str, delta: str | None = None, delta_type: str = "up") -> None:
    delta_html = f'<div class="metric-delta delta-{delta_type}">{delta}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def get_loaded_artifacts():
    model, preprocessor = load_model_bundle(ARTIFACTS_DIR)
    metrics_path = ARTIFACTS_DIR / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    return model, preprocessor, metrics


@st.cache_data
def get_reference_stats() -> Dict[str, float]:
    df, _, _ = load_and_clean_dataset(DATASET_PATH)
    return {
        "age": float(df["age"].mean()),
        "trestbps": float(df["trestbps"].mean()),
        "chol": float(df["chol"].mean()),
        "thalach": float(df["thalach"].mean()),
        "oldpeak": float(df["oldpeak"].mean()),
    }


def render_header(is_dark: bool) -> None:
    left, right = st.columns([8, 1.3])
    with left:
        st.markdown(
            """
            <div>
                <h1 class="brand-title">Heart Disease Risk Predictor</h1>
                <div class="brand-subtitle">
                    PyTorch Deep Learning Classifier (HeartDiseaseMLP &bull; LayerNorm + SiLU + Dropout &bull; 302 Unique Clinical Records)
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        label = "☀️ Light" if is_dark else "🌙 Dark"
        st.button(label, on_click=toggle_theme, width="stretch")


def render_kpi_strip(metrics: Dict[str, Any]) -> None:
    cv_mlp = metrics.get("cross_validation_5fold_dev", {}).get("pytorch_mlp_cv", {})
    mlp_test = metrics.get("pytorch_mlp", {}).get("test", {})
    lr_test = metrics.get("baselines", {}).get("logistic_regression", {}).get("test", {})
    dataset_info = metrics.get("dataset", {})
    best_epoch = metrics.get("pytorch_mlp", {}).get("best_epoch", "-")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card(
            "5-Fold CV ROC-AUC",
            f"{cv_mlp.get('roc_auc_mean', 0.0):.3f}",
            delta=f"± {cv_mlp.get('roc_auc_std', 0.0):.3f} on 241 dev rows",
            delta_type="up",
        )
    with c2:
        render_metric_card(
            "5-Fold CV Accuracy",
            f"{cv_mlp.get('accuracy_mean', 0.0) * 100:.1f}%",
            delta=f"F1 {cv_mlp.get('f1_mean', 0.0):.3f} ± {cv_mlp.get('f1_std', 0.0):.3f}",
            delta_type="up",
        )
    with c3:
        diff = mlp_test.get("roc_auc", 0.0) - lr_test.get("roc_auc", 0.0)
        render_metric_card(
            "Held-Out Test ROC-AUC",
            f"{mlp_test.get('roc_auc', 0.0):.3f}",
            delta=f"+{diff:.3f} vs Logistic Regression",
            delta_type="up" if diff >= 0 else "warn",
        )
    with c4:
        render_metric_card(
            "Model Convergence",
            f"Epoch {best_epoch}",
            delta=f"{dataset_info.get('preprocessed_feature_dim', 24)} features • {dataset_info.get('clean_rows', 302)} clean rows",
            delta_type="warn",
        )


def render_single_patient_tab(model, preprocessor) -> None:
    st.markdown(
        '<div class="panel-subtitle">Select a clinical preset or adjust patient measurements below to run real-time PyTorch MLP inference.</div>',
        unsafe_allow_html=True,
    )

    p_col1, p_col2, p_col3, _ = st.columns([1.4, 1.4, 2.0, 2.2])
    with p_col1:
        st.button(
            "Load Low-Risk Profile",
            on_click=apply_preset,
            args=("Low Risk Sample",),
            width="stretch",
        )
    with p_col2:
        st.button(
            "Load High-Risk Profile",
            on_click=apply_preset,
            args=("High Risk Sample",),
            width="stretch",
        )
    with p_col3:
        st.button(
            "Load Missing-Data Profile (ca=4, thal=0)",
            on_click=apply_preset,
            args=("Missing Markers (ca=4, thal=0)",),
            width="stretch",
        )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<div class="panel-title">Demographics & Vitals</div>', unsafe_allow_html=True)
        age = st.slider("Age (years)", min_value=20, max_value=90, key="inp_age")
        sex = st.selectbox(
            "Sex",
            options=[0, 1],
            key="inp_sex",
            format_func=lambda x: "0 — Female" if x == 0 else "1 — Male",
        )
        trestbps = st.slider("Resting Blood Pressure (mm Hg)", min_value=80, max_value=220, key="inp_trestbps")
        chol = st.slider("Serum Cholesterol (mg/dl)", min_value=100, max_value=600, key="inp_chol")
        fbs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dl",
            options=[0, 1],
            key="inp_fbs",
            format_func=lambda x: "0 — False (≤ 120)" if x == 0 else "1 — True (> 120)",
        )

    with col2:
        st.markdown('<div class="panel-title">Symptoms & Resting ECG</div>', unsafe_allow_html=True)
        cp = st.selectbox(
            "Chest Pain Type (cp)",
            options=list(CP_LABELS.keys()),
            key="inp_cp",
            format_func=lambda x: CP_LABELS[x],
        )
        restecg = st.selectbox(
            "Resting ECG Results (restecg)",
            options=list(RESTECG_LABELS.keys()),
            key="inp_restecg",
            format_func=lambda x: RESTECG_LABELS[x],
        )
        thalach = st.slider("Max Heart Rate Achieved (thalach)", min_value=60, max_value=220, key="inp_thalach")
        exang = st.selectbox(
            "Exercise-Induced Angina (exang)",
            options=[0, 1],
            key="inp_exang",
            format_func=lambda x: "0 — No" if x == 0 else "1 — Yes",
        )

    with col3:
        st.markdown('<div class="panel-title">Exercise Stress & Imaging</div>', unsafe_allow_html=True)
        oldpeak = st.slider("ST Depression (oldpeak)", min_value=0.0, max_value=6.5, step=0.1, key="inp_oldpeak")
        slope = st.selectbox(
            "Peak Exercise ST Slope (slope)",
            options=list(SLOPE_LABELS.keys()),
            key="inp_slope",
            format_func=lambda x: SLOPE_LABELS[x],
        )
        ca = st.selectbox(
            "Major Vessels Colored (ca)",
            options=list(CA_LABELS.keys()),
            key="inp_ca",
            format_func=lambda x: CA_LABELS[x],
        )
        thal = st.selectbox(
            "Thalassemia (thal)",
            options=list(THAL_LABELS.keys()),
            key="inp_thal",
            format_func=lambda x: THAL_LABELS[x],
        )
        threshold = st.slider("Decision Threshold", min_value=0.20, max_value=0.80, value=0.50, step=0.05)

    patient_record = {
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal,
    }
    st.session_state.patient_inputs = patient_record

    pred_df = predict_dataframe(pd.DataFrame([patient_record]), model, preprocessor, threshold=threshold)
    prob = float(pred_df["disease_probability"].iloc[0])
    pred_label = str(pred_df["predicted_label"].iloc[0])
    pred_target = int(pred_df["predicted_target"].iloc[0])

    if prob >= 0.70:
        tier_text, badge_cls = "High Risk", "badge-red"
    elif prob >= 0.40:
        tier_text, badge_cls = "Moderate / Borderline Risk", "badge-amber"
    else:
        tier_text, badge_cls = "Low Risk", "badge-green"

    res_left, res_right = st.columns([1.2, 1.8])
    with res_left:
        missing_notes = []
        if ca == 4:
            missing_notes.append("<code>ca=4</code> flagged as missing & imputed")
        if thal == 0:
            missing_notes.append("<code>thal=0</code> flagged as missing & imputed")
        missing_html = (
            f'<div style="margin-top:0.55rem; font-size:0.78rem; color:var(--amber);">Missingness flags active: {", ".join(missing_notes)}</div>'
            if missing_notes
            else ""
        )

        st.markdown(
            f"""
            <div class="risk-banner">
                <div class="metric-label">Predicted Classification (Threshold {threshold:.2f})</div>
                <div style="display:flex; align-items:center; gap:0.75rem; margin-top:0.35rem;">
                    <span class="metric-value" style="margin:0;">{prob * 100:.1f}%</span>
                    <span class="badge {badge_cls}">{tier_text}</span>
                </div>
                <div style="margin-top:0.45rem; font-size:0.95rem; font-weight:600;">
                    Prediction: {"Heart Disease Positive (1)" if pred_target == 1 else "No Heart Disease (0)"} &mdash; {pred_label}
                </div>
                {missing_html}
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(min(max(prob, 0.0), 1.0))
        st.caption("Educational ML demonstration on UCI Heart Disease data — not a substitute for clinical diagnosis.")

    with res_right:
        ref_means = get_reference_stats()
        what_if_rows = []
        for feat, label, delta_step in [
            ("thalach", "Max Heart Rate (+15 bpm)", 15),
            ("oldpeak", "ST Depression (-0.8)", -0.8),
            ("trestbps", "Resting BP (-15 mm Hg)", -15),
            ("chol", "Cholesterol (-40 mg/dl)", -40),
        ]:
            mod = dict(patient_record)
            mod[feat] = max(0.0, float(mod[feat]) + delta_step)
            mod_prob = float(predict_dataframe(pd.DataFrame([mod]), model, preprocessor, threshold=threshold)["disease_probability"].iloc[0])
            what_if_rows.append(
                {
                    "Scenario": label,
                    "Delta Prob": f"{(mod_prob - prob) * 100:+.1f}%",
                    "New Prob": f"{mod_prob * 100:.1f}%",
                }
            )

        rows_html = "".join(
            f"<tr><td>{r['Scenario']}</td><td>{r['Delta Prob']}</td><td>{r['New Prob']}</td></tr>"
            for r in what_if_rows
        )
        st.markdown(
            f"""
            <div class="panel-card">
                <div class="panel-title">Local Sensitivity Check (PyTorch What-If Perturbations)</div>
                <div class="panel-subtitle">Dataset averages: Age {ref_means['age']:.1f} | Resting BP {ref_means['trestbps']:.0f} | Chol {ref_means['chol']:.0f} | Max HR {ref_means['thalach']:.0f} | Oldpeak {ref_means['oldpeak']:.2f}</div>
                <table class="data-table">
                    <thead><tr><th>Perturbation</th><th>Risk Shift</th><th>Updated Prob</th></tr></thead>
                    <tbody>{rows_html}</tbody>
                </table>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_batch_tab(model, preprocessor, is_dark: bool) -> None:
    st.markdown(
        '<div class="panel-subtitle">Upload a CSV with the 13 clinical feature columns or test batch scoring directly on records from <code>heart_disease.csv</code>.</div>',
        unsafe_allow_html=True,
    )

    c_up, c_sample = st.columns([2, 1])
    with c_up:
        uploaded = st.file_uploader("Upload Patient CSV", type=["csv"])
    with c_sample:
        st.markdown("<div style='height:1.75rem;'></div>", unsafe_allow_html=True)
        use_sample = st.button("Score Sample 30 Rows from heart_disease.csv", width="stretch")

    batch_df: pd.DataFrame | None = None
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
    elif use_sample:
        raw_df = pd.read_csv(DATASET_PATH).drop_duplicates().head(30)
        batch_df = raw_df

    if batch_df is None:
        st.info(f"Required input columns: {', '.join(RAW_FEATURE_COLUMNS)}")
        return

    try:
        scored = predict_dataframe(batch_df, model, preprocessor)
    except ValueError as exc:
        st.error(str(exc))
        return

    pos_rate = float((scored["predicted_target"] == 1).mean() * 100)
    mean_prob = float(scored["disease_probability"].mean() * 100)

    k1, k2, k3 = st.columns(3)
    with k1:
        render_metric_card("Rows Scored", str(len(scored)))
    with k2:
        render_metric_card("Predicted Positive Rate", f"{pos_rate:.1f}%")
    with k3:
        render_metric_card("Mean Predicted Probability", f"{mean_prob:.1f}%")

    chart_color = "#3b82f6" if is_dark else "#2563eb"
    hist_chart = (
        alt.Chart(scored)
        .mark_bar(color=chart_color, cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("disease_probability:Q", bin=alt.Bin(maxbins=12), title="Predicted Disease Probability"),
            y=alt.Y("count()", title="Patients"),
            tooltip=["count()"],
        )
        .properties(height=240)
    )
    st.altair_chart(hist_chart, width="stretch")

    display_cols = [c for c in ["age", "sex", "cp", "trestbps", "chol", "thalach", "oldpeak", "ca", "thal", "disease_probability", "predicted_label"] if c in scored.columns]
    if "target" in scored.columns:
        display_cols.append("target")
    st.dataframe(scored[display_cols], width="stretch", hide_index=True)

    csv_bytes = scored.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Scored Predictions CSV",
        data=csv_bytes,
        file_name="heart_disease_predictions.csv",
        mime="text/csv",
    )


def render_diagnostics_tab(metrics: Dict[str, Any]) -> None:
    cv = metrics.get("cross_validation_5fold_dev", {})
    mlp_cv = cv.get("pytorch_mlp_cv", {})
    lr_cv = cv.get("logistic_regression_cv", {})
    mlp = metrics.get("pytorch_mlp", {})
    baselines = metrics.get("baselines", {})
    lr = baselines.get("logistic_regression", {})
    maj = baselines.get("majority_class_test", {})

    rows = [
        ("PyTorch MLP (5-Fold CV Dev)", f"{mlp_cv.get('accuracy_mean', 0)*100:.1f}%", f"{mlp_cv.get('f1_mean', 0):.3f}", f"{mlp_cv.get('roc_auc_mean', 0):.3f}", f"{mlp_cv.get('log_loss_mean', 0):.3f}"),
        ("Logistic Regression (5-Fold CV Dev)", f"{lr_cv.get('accuracy_mean', 0)*100:.1f}%", f"{lr_cv.get('f1_mean', 0):.3f}", f"{lr_cv.get('roc_auc_mean', 0):.3f}", f"{lr_cv.get('log_loss_mean', 0):.3f}"),
        ("PyTorch MLP (Held-Out Test)", f"{mlp.get('test', {}).get('accuracy', 0)*100:.1f}%", f"{mlp.get('test', {}).get('f1', 0):.3f}", f"{mlp.get('test', {}).get('roc_auc', 0):.3f}", f"{mlp.get('test', {}).get('log_loss', 0):.3f}"),
        ("Logistic Regression (Held-Out Test)", f"{lr.get('test', {}).get('accuracy', 0)*100:.1f}%", f"{lr.get('test', {}).get('f1', 0):.3f}", f"{lr.get('test', {}).get('roc_auc', 0):.3f}", f"{lr.get('test', {}).get('log_loss', 0):.3f}"),
        ("Majority Class Baseline (Test)", f"{maj.get('accuracy', 0)*100:.1f}%", f"{maj.get('f1', 0):.3f}", f"{maj.get('roc_auc', 0):.3f}", f"{maj.get('log_loss', 0):.3f}"),
    ]
    rows_html = "".join(
        f"<tr><td>{name}</td><td>{acc}</td><td>{f1}</td><td>{auc}</td><td>{loss}</td></tr>"
        for name, acc, f1, auc, loss in rows
    )
    st.markdown(
        f"""
        <div class="panel-card">
            <div class="panel-title">Model & Baseline Performance Summary</div>
            <div class="panel-subtitle">Strict train-only preprocessing fit; stratified 60/20/20 split (180 train / 61 val / 61 test) after deduplicating 303 &rarr; 302 rows.</div>
            <table class="data-table">
                <thead><tr><th>Model & Evaluation Scope</th><th>Accuracy</th><th>F1 Score</th><th>ROC-AUC</th><th>Log-Loss</th></tr></thead>
                <tbody>{rows_html}</tbody>
            </table>
        </div>
        """,
        unsafe_allow_html=True,
    )

    p1, p2 = st.columns(2)
    curves_path = ARTIFACTS_DIR / "training_curves.png"
    eval_path = ARTIFACTS_DIR / "evaluation_plots.png"
    with p1:
        with st.container(border=True):
            st.markdown('<div class="panel-title">Training & Validation Curves</div><div class="panel-subtitle">BCE loss, accuracy, and ROC-AUC across epochs with early stopping at epoch 12.</div>', unsafe_allow_html=True)
            if curves_path.exists():
                st.image(str(curves_path), width="stretch")
    with p2:
        with st.container(border=True):
            st.markdown('<div class="panel-title">Held-Out Test Confusion Matrix & Curves</div><div class="panel-subtitle">PyTorch MLP vs Logistic Regression ROC and Precision-Recall curves on the 61-patient test set.</div>', unsafe_allow_html=True)
            if eval_path.exists():
                st.image(str(eval_path), width="stretch")


def main() -> None:
    init_state()
    is_dark = st.session_state.theme == "dark"
    inject_css(is_dark)

    render_header(is_dark)

    try:
        model, preprocessor, metrics = get_loaded_artifacts()
    except FileNotFoundError as exc:
        st.error(f"{exc} Run `.venv/bin/python train.py` first.")
        st.stop()

    render_kpi_strip(metrics)

    tab_predict, tab_batch, tab_diag = st.tabs(
        ["Single Patient Predictor", "Batch CSV Scoring", "Model Diagnostics"]
    )
    with tab_predict:
        render_single_patient_tab(model, preprocessor)
    with tab_batch:
        render_batch_tab(model, preprocessor, is_dark)
    with tab_diag:
        render_diagnostics_tab(metrics)


if __name__ == "__main__":
    main()
