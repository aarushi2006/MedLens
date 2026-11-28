import json
from pathlib import Path

import pandas as pd
import streamlit as st

from predict import predict

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
RESULTS_FILE = ROOT / "results" / "comparison.csv"

st.set_page_config(
    page_title="MedLens | Clinical Research Demo",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------- THEME -----------------------------

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp { background: #F4F7F7; color: #1D3038; }
    [data-testid="stHeader"] { background: rgba(244,247,247,0.92); }
    [data-testid="stSidebar"] {
        background: #17323B;
        border-right: 1px solid #284650;
    }
    [data-testid="stSidebar"] * { color: #F4FAFA !important; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        padding: 7px 9px;
        border-radius: 8px;
    }
    .block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1440px; }
    .hero {
        background: linear-gradient(115deg, #17323B 0%, #245B5B 100%);
        border: 1px solid #2B6664;
        border-radius: 18px;
        padding: 28px 32px;
        margin-bottom: 20px;
        color: white;
    }
    .hero-kicker {
        color: #A8D8D1; font-size: 11px; font-weight: 700;
        letter-spacing: 2px; text-transform: uppercase;
    }
    .hero-title {
        font-family: 'Manrope', sans-serif; font-size: 35px;
        font-weight: 800; margin: 5px 0 4px; color: #FFFFFF;
    }
    .hero-sub { color: #D8E9E7; font-size: 14px; margin: 0; }
    .section-kicker {
        color: #287C76; font-size: 11px; font-weight: 700;
        letter-spacing: 1.5px; text-transform: uppercase;
        margin-bottom: 4px;
    }
    .section-title {
        font-family: 'Manrope', sans-serif; color: #1D3740;
        font-size: 24px; font-weight: 800; margin: 0 0 5px;
    }
    .muted { color: #687B81; font-size: 13px; }
    .stage-card {
        background: #FFFFFF; border: 1px solid #DDE7E7;
        border-radius: 14px; padding: 19px 20px; min-height: 175px;
    }
    .stage-number { color: #27847B; font-size: 11px; font-weight: 800; letter-spacing: 1.3px; }
    .stage-name { color: #1E3942; font-family: 'Manrope', sans-serif;
        font-size: 20px; font-weight: 800; margin: 8px 0 4px; }
    .stage-detail { color: #63777D; font-size: 12px; line-height: 1.5; }
    .result-positive {
        background: #FFF4F0; border: 1px solid #F0C7B9;
        color: #9D4433; border-radius: 11px; padding: 13px 15px;
        font-weight: 700;
    }
    .result-negative {
        background: #EDF7F3; border: 1px solid #C5E3D7;
        color: #246B55; border-radius: 11px; padding: 13px 15px;
        font-weight: 700;
    }
    .small-note { color: #687B81; font-size: 11px; }
    div.stButton > button[kind="primary"],
    div.stFormSubmitButton > button[kind="primary"] {
        background: #20766E; color: white; border: 0;
        border-radius: 9px; min-height: 44px; font-weight: 700;
    }
    div.stButton > button[kind="primary"]:hover,
    div.stFormSubmitButton > button[kind="primary"]:hover {
        background: #185E58; color: white; border: 0;
    }
    div[data-testid="stMetric"] {
        background: white; border: 1px solid #DDE7E7;
        padding: 13px 15px; border-radius: 12px;
    }
    div[data-testid="stExpander"] {
        background: white; border: 1px solid #DDE7E7; border-radius: 11px;
    }
    hr { border-color: #DDE7E7; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------- CONFIG -----------------------------

LABELS = {
    "postoperative_aki": "Postoperative AKI",
    "aki_progression14": "14-day AKI progression",
    "dialysis14": "14-day dialysis requirement",
    "death14": "14-day mortality",
    "primary_outcome": "14-day composite outcome",
    "Death_28D": "28-day CRRT mortality",
    "Death_90D": "90-day CRRT mortality",
}

STAGES = {
    "Overview": {
        "result_stage": None,
        "targets": [],
        "title": "Overview",
    },
    "Stage 1 | Early AKI": {
        "result_stage": "1 - Early AKI",
        "targets": ["postoperative_aki"],
        "title": "Early / Postoperative AKI",
        "cohort": "VitalDB surgical cohort",
        "description": "Estimate the model score for creatinine-defined postoperative AKI using preoperative information.",
        "accent": "#3976B8",
    },
    "Stage 2 | AKI Complications": {
        "result_stage": "2 - AKI complications",
        "targets": [
            "aki_progression14",
            "dialysis14",
            "death14",
            "primary_outcome",
        ],
        "title": "AKI Complications",
        "cohort": "KAT-AKI cohort",
        "description": "Explore four separate 14-day outcomes for a patient who already has AKI.",
        "accent": "#27847B",
    },
    "Stage 3 | CRRT Mortality": {
        "result_stage": "3 - CRRT mortality",
        "targets": ["Death_28D", "Death_90D"],
        "title": "CRRT Mortality",
        "cohort": "CRRT cohort",
        "description": "Estimate separate 28-day and 90-day mortality model scores using CRRT cohort inputs.",
        "accent": "#A87935",
    },
}

# Friendly labels for the model's stored feature names.
FEATURE_LABELS = {
    "age": "Age (years)",
    "sex": "Sex",
    "bmi": "Body mass index (BMI)",
    "preop_htn": "Preoperative hypertension",
    "preop_dm": "Preoperative diabetes",
    "preop_cr": "Preoperative creatinine",
    "asa": "ASA physical status",
    "emop": "Emergency operation",
    "department": "Surgical department",
    "optype": "Operation type",
    "preop_ecg": "Preoperative ECG",
    "preop_pft": "Preoperative pulmonary function test",
    "preop_hb": "Preoperative haemoglobin",
    "preop_plt": "Preoperative platelet count",
    "preop_pt": "Preoperative prothrombin time",
    "preop_aptt": "Preoperative APTT",
    "preop_na": "Preoperative sodium",
    "preop_k": "Preoperative potassium",
    "preop_gluc": "Preoperative glucose",
    "preop_alb": "Preoperative albumin",
    "preop_ast": "Preoperative AST",
    "preop_alt": "Preoperative ALT",
    "preop_bun": "Preoperative BUN",
    "age_int": "Age (years)",
    "femalesex": "Female sex indicator",
    "hospital": "Hospital code",
    "ckd_pmhx": "History of chronic kidney disease",
    "chf_pmhx": "History of congestive heart failure",
    "dm_pmhx": "History of diabetes",
    "htn_pmhx": "History of hypertension",
    "cirrhosis_pmhx": "History of cirrhosis",
    "baseline_creat": "Baseline creatinine",
    "age_over_90": "Age over 90 indicator",
    "Age": "Age (years)",
    "Sex": "Sex code",
    "MI": "History of myocardial infarction",
    "CHF": "History of congestive heart failure",
    "Cerebrovascular_dis": "Cerebrovascular disease",
    "PVD": "Peripheral vascular disease",
    "dementia": "History of dementia",
    "DM": "History of diabetes",
    "HTN": "History of hypertension",
    "COPD": "History of COPD",
    "K_0h": "Potassium at CRRT initiation",
    "tCO2_0h": "Total CO₂ at CRRT initiation",
    "P_0h": "Phosphate at CRRT initiation",
    "pre_Cr": "Pre-CRRT creatinine",
    "CCI": "Charlson Comorbidity Index",
    "BMI_ICU": "BMI at ICU admission",
    "SBP_0h": "Systolic blood pressure at initiation",
    "DBP_0h": "Diastolic blood pressure at initiation",
    "MAP_0h": "Mean arterial pressure at initiation",
    "MV_CRRT": "Mechanical ventilation during CRRT",
    "WBC_0h": "White blood cell count at initiation",
    "Hb_0h": "Haemoglobin at initiation",
    "BUN_0h": "BUN at initiation",
    "Cr_0h": "Creatinine at initiation",
    "alb_0h": "Albumin at initiation",
    "CRP_0h": "CRP at initiation",
    "GFR_0h": "GFR at initiation",
    "UO_2hrs": "Urine output over 2 hours",
    "APA_II_CRRT_0h": "APACHE II score at CRRT initiation",
    "SOFA_CRRT_0h": "SOFA score at CRRT initiation",
    "CRRTcause": "CRRT indication code",
    "AKIN": "AKIN stage",
    "AKIcause": "AKI cause code",
}

BINARY_FEATURES = {
    "preop_htn", "preop_dm", "emop", "femalesex", "ckd_pmhx",
    "chf_pmhx", "dm_pmhx", "htn_pmhx", "cirrhosis_pmhx",
    "age_over_90", "MI", "CHF", "Cerebrovascular_dis", "PVD",
    "dementia", "DM", "HTN", "COPD", "MV_CRRT",
}

# ----------------------------- DATA HELPERS -----------------------------

@st.cache_data
def load_results():
    if not RESULTS_FILE.exists():
        return pd.DataFrame()
    return pd.read_csv(RESULTS_FILE)


def load_spec(target):
    path = MODELS_DIR / f"{target}.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing model specification: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def pretty_feature(name):
    return FEATURE_LABELS.get(name, name.replace("_", " ").title())


def display_metric(value, digits=3):
    try:
        if pd.isna(value):
            return "—"
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def get_stage_results(results, stage_key):
    if results.empty or "stage" not in results.columns:
        return pd.DataFrame()
    return results[results["stage"] == stage_key].copy()


def show_metric_table(data):
    if data.empty:
        st.info("No evaluation rows were found for this module in results/comparison.csv.")
        return

    columns = [
        c for c in [
            "target", "roc_auc", "average_precision", "accuracy",
            "precision", "recall", "f1", "brier"
        ] if c in data.columns
    ]
    table = data[columns].copy()
    if "target" in table.columns:
        table["target"] = table["target"].map(lambda x: LABELS.get(x, x))
    rename = {
        "target": "Prediction task",
        "roc_auc": "ROC-AUC",
        "average_precision": "Average Precision",
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1-score",
        "brier": "Brier score",
    }
    table = table.rename(columns=rename)
    numeric_cols = table.select_dtypes(include="number").columns
    table[numeric_cols] = table[numeric_cols].round(3)
    st.dataframe(table, use_container_width=True, hide_index=True)


def show_confusion(row):
    required = {"tn", "fp", "fn", "tp"}
    if not required.issubset(row.index):
        st.caption("Confusion counts are not available in this comparison file.")
        return
    matrix = pd.DataFrame(
        [[int(row["tn"]), int(row["fp"])],
         [int(row["fn"]), int(row["tp"])]],
        index=["Actual negative", "Actual positive"],
        columns=["Predicted negative", "Predicted positive"],
    )
    st.dataframe(matrix, use_container_width=True)


# ----------------------------- INPUT FORM -----------------------------

def render_feature_input(feature, spec, column):
    default = spec["example"][feature]
    options_map = spec.get("options", {})
    categorical = set(spec.get("categorical", []))

    with column:
        label = pretty_feature(feature)
        if feature in options_map:
            options = options_map[feature]
            try:
                index = options.index(default)
            except ValueError:
                index = 0
            return st.selectbox(
                label,
                options=options,
                index=index,
                key=f"{st.session_state.get('active_page','page')}_{feature}",
                help=f"Model input field: {feature}",
            )

        if feature in BINARY_FEATURES:
            numeric_default = int(float(default))
            choices = [0, 1]
            return st.selectbox(
                label,
                options=choices,
                index=choices.index(numeric_default) if numeric_default in choices else 0,
                format_func=lambda x: "No / 0" if x == 0 else "Yes / 1",
                key=f"{st.session_state.get('active_page','page')}_{feature}",
                help=f"Binary model input: {feature}",
            )

        if feature in categorical:
            return st.text_input(
                label,
                value=str(default),
                key=f"{st.session_state.get('active_page','page')}_{feature}",
                help=f"Categorical model input: {feature}",
            )

        return st.number_input(
            label,
            value=float(default),
            format="%.4f",
            key=f"{st.session_state.get('active_page','page')}_{feature}",
            help=f"Numeric model input: {feature}",
        )


def render_prediction_form(targets, stage_key):
    # All models within each stage have the same feature schema in this repository.
    # Read the first model's specification, then verify the rest before using one form.
    specs = {target: load_spec(target) for target in targets}
    reference_features = specs[targets[0]]["features"]

    for target, spec in specs.items():
        if spec["features"] != reference_features:
            st.error(
                "The selected models do not share the same input schema. "
                "The form has been stopped to avoid sending incorrect features."
            )
            return

    spec = specs[targets[0]]
    st.markdown("### Patient information")
    st.caption(
        "Enter values available at the prediction time defined for this cohort. "
        "Prefilled values are illustrative examples from the model specifications; "
        "replace them with the intended demonstration inputs."
    )

    values = {}
    form_key = "patient_form_" + stage_key.replace(" ", "_").replace("-", "_")

    with st.form(form_key):
        # Group into three columns for a compact, readable clinical form.
        columns = st.columns(3)
        for i, feature in enumerate(reference_features):
            values[feature] = render_feature_input(
                feature, spec, columns[i % len(columns)]
            )

        submitted = st.form_submit_button(
            "Run prediction",
            type="primary",
            use_container_width=True,
        )

    if not submitted:
        return

    st.session_state[f"prediction_values_{stage_key}"] = values
    st.session_state[f"prediction_submitted_{stage_key}"] = True


def show_prediction_results(targets, stage_key):
    if not st.session_state.get(f"prediction_submitted_{stage_key}", False):
        return

    values = st.session_state.get(f"prediction_values_{stage_key}", {})
    st.markdown("---")
    st.markdown("### Model output")
    st.caption(
        "Each outcome is produced by its own saved Logistic Regression pipeline. "
        "The score is not a calibrated clinical probability."
    )

    outputs = []
    errors = []

    for target in targets:
        try:
            output = predict(target, values)
            outputs.append(output)
        except Exception as exc:
            errors.append((target, str(exc)))

    if errors:
        for target, message in errors:
            st.error(f"{LABELS.get(target, target)}: {message}")

    if not outputs:
        return

    cols = st.columns(len(outputs))
    for col, output in zip(cols, outputs):
        target = output["target"]
        score = float(output["score"])
        threshold = float(output["threshold"])
        prediction = int(output["prediction"])

        with col:
            with st.container(border=True):
                st.markdown(f"**{LABELS.get(target, target)}**")
                st.metric("Model score", f"{score:.1%}")
                st.progress(max(0.0, min(1.0, score)))
                st.caption(f"Saved decision threshold: {threshold:.3f}")
                if prediction == 1:
                    st.markdown(
                        '<div class="result-positive">Positive model classification</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        '<div class="result-negative">Negative model classification</div>',
                        unsafe_allow_html=True,
                    )

    st.info(
        "Interpretation: a positive or negative label is the model's threshold-based "
        "classification for this input. It is not a diagnosis, treatment recommendation "
        "or independently validated patient-risk estimate."
    )


# ----------------------------- PERFORMANCE VIEW -----------------------------

def performance_section(data):
    if data.empty:
        st.info("Evaluation results were not found for this stage.")
        return

    st.markdown("### Evaluation summary")
    show_metric_table(data)

    if "target" in data.columns and "roc_auc" in data.columns:
        chart = data[["target", "roc_auc"]].copy()
        chart["Prediction task"] = chart["target"].map(
            lambda x: LABELS.get(x, x)
        )
        chart = chart.set_index("Prediction task")[["roc_auc"]]
        st.markdown("### ROC-AUC by prediction task")
        st.bar_chart(chart, use_container_width=True)

    st.markdown("### Detailed model evaluation")
    for _, row in data.iterrows():
        target = row.get("target", "")
        title = LABELS.get(target, target)
        with st.expander(title + " — detailed results"):
            metric_cols = st.columns(4)
            for col, field, label in zip(
                metric_cols,
                ["roc_auc", "average_precision", "precision", "recall"],
                ["ROC-AUC", "Average Precision", "Precision", "Recall"],
            ):
                if field in row.index:
                    col.metric(label, display_metric(row[field]))
            metric_cols2 = st.columns(4)
            for col, field, label in zip(
                metric_cols2,
                ["f1", "accuracy", "brier", "threshold"],
                ["F1-score", "Accuracy", "Brier score", "Threshold"],
            ):
                if field in row.index:
                    col.metric(label, display_metric(row[field]))
            show_confusion(row)


# ----------------------------- PAGES -----------------------------

def render_overview(results):
    st.markdown('<div class="section-kicker">Dashboard overview</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Three clinical contexts. Seven independent models.</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="muted">Choose a stage to enter cohort-specific information and view its saved model outputs.</p>',
        unsafe_allow_html=True,
    )

    stage_cards = [
        ("01", "Early AKI", "VitalDB", "23 preoperative inputs", "1 prediction task", "#3976B8"),
        ("02", "AKI Complications", "KAT-AKI", "10 baseline inputs", "4 prediction tasks", "#27847B"),
        ("03", "CRRT Mortality", "CRRT cohort", "33 baseline / initiation-time inputs", "2 prediction tasks", "#A87935"),
    ]
    cols = st.columns(3)
    page_names = list(STAGES.keys())[1:]
    for col, card, page_name in zip(cols, stage_cards, page_names):
        number, title, cohort, inputs, tasks, accent = card
        with col:
            st.markdown(
                f"""
                <div class="stage-card" style="border-top:4px solid {accent}">
                    <div class="stage-number">STAGE {number}</div>
                    <div class="stage-name">{title}</div>
                    <div class="stage-detail"><b>{cohort}</b><br>{inputs}<br>{tasks}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button(f"Open {title}", key=f"open_{number}", use_container_width=True):
                st.session_state["active_page"] = page_name
                st.rerun()

    st.markdown("---")
    st.markdown("### Combined model performance")
    show_metric_table(results)

    if not results.empty and {"target", "roc_auc"}.issubset(results.columns):
        chart = results[["target", "roc_auc"]].copy()
        chart["Prediction task"] = chart["target"].map(
            lambda x: LABELS.get(x, x)
        )
        st.markdown("### ROC-AUC comparison")
        st.bar_chart(
            chart.set_index("Prediction task")[["roc_auc"]],
            use_container_width=True,
        )


def render_stage(page_name, results):
    config = STAGES[page_name]
    st.markdown(
        f'<div class="section-kicker">{page_name.split("|")[0].strip()} / CLINICAL MODULE</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="section-title">{config["title"]}</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<p class="muted">{config["cohort"]} · {config["description"]}</p>',
        unsafe_allow_html=True,
    )

    stage_data = get_stage_results(results, config["result_stage"])
    tab_performance, tab_patient = st.tabs(
        ["Model performance", "Enter patient details"]
    )

    with tab_performance:
        performance_section(stage_data)

    with tab_patient:
        if page_name == "Stage 3 | CRRT Mortality":
            st.warning(
                "Before using UO_2hrs, verify from the source data dictionary that "
                "this measurement is available at the intended prediction time. "
                "If it represents future monitoring, it must not be used for an "
                "instant-at-initiation prediction."
            )
        render_prediction_form(config["targets"], config["result_stage"])
        show_prediction_results(config["targets"], config["result_stage"])


# ----------------------------- APP SHELL -----------------------------

results = load_results()

with st.sidebar:
    st.markdown("## 🩺 MedLens")
    st.caption("THREE-STAGE KIDNEY OUTCOME RESEARCH")
    st.divider()

    pages = list(STAGES.keys())
    current_page = st.session_state.get("active_page", "Overview")
    if current_page not in pages:
        current_page = "Overview"

    selected_page = st.radio(
        "NAVIGATION",
        pages,
        index=pages.index(current_page),
        label_visibility="collapsed",
    )
    st.session_state["active_page"] = selected_page

    st.divider()
    st.markdown("**How to use**")
    st.caption("1. Select a clinical stage.")
    st.caption("2. Enter the required cohort-specific inputs.")
    st.caption("3. Run the saved model prediction.")
    st.caption("4. Review the score and threshold-based output.")
    st.divider()
    st.caption("Academic research demonstration only.")

st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker">Clinical machine learning research prototype</div>
        <div class="hero-title">MedLens</div>
        <p class="hero-sub">Kidney injury and clinical outcome prediction across three independent cohorts</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.warning(
    "Important: MedLens is not clinically validated. Model scores are not calibrated "
    "patient risks and must not be used for diagnosis, treatment or patient-management decisions."
)

if results.empty:
    st.error(
        "Could not find results/comparison.csv. Make sure you are running app.py "
        "from the MedLens project root and that the results folder is present."
    )
elif selected_page == "Overview":
    render_overview(results)
else:
    render_stage(selected_page, results)

st.markdown("---")
st.markdown(
    '<p class="small-note">MedLens · Logistic Regression · VitalDB / KAT-AKI / CRRT · Research prototype</p>',
    unsafe_allow_html=True,
)
