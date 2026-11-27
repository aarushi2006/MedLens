
import streamlit as st
import pandas as pd
import json
from pathlib import Path

from predict import predict

ROOT = Path(__file__).resolve().parent

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="MedLens | Kidney Risk Intelligence",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- STYLING ----------------

st.markdown("""
<style>
.stApp {
    background-color: #F5F7F8;
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}
.hero {
    background: linear-gradient(120deg, #142D35, #24545A);
    padding: 30px;
    border-radius: 16px;
    color: white;
    margin-bottom: 22px;
}
.hero h1 {
    color: white;
    font-size: 36px;
    margin-bottom: 5px;
}
.hero p {
    color: #D8E8E7;
    font-size: 14px;
}
.section-card {
    background: white;
    border: 1px solid #E2E8EA;
    padding: 20px;
    border-radius: 13px;
    margin-bottom: 12px;
}
div.stButton > button[kind="primary"] {
    background-color: #176B61;
    border: none;
}
</style>
""", unsafe_allow_html=True)

# ---------------- DATA ----------------

results = pd.read_csv(ROOT / "results" / "comparison.csv")

LABELS = {
    "postoperative_aki": "Postoperative AKI",
    "aki_progression14": "14-day AKI progression",
    "dialysis14": "14-day dialysis requirement",
    "death14": "14-day mortality",
    "primary_outcome": "14-day composite outcome",
    "Death_28D": "28-day CRRT mortality",
    "Death_90D": "90-day CRRT mortality"
}

STAGES = {
    "Overview": None,
    "Stage 1 | Early AKI": "1 - Early AKI",
    "Stage 2 | AKI Complications": "2 - AKI complications",
    "Stage 3 | CRRT Mortality": "3 - CRRT mortality"
}

# ---------------- SIDEBAR ----------------

st.sidebar.markdown("## 🩺 MedLens")
st.sidebar.caption("Kidney Risk Intelligence Platform")
st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    list(STAGES.keys())
)

st.sidebar.divider()
st.sidebar.info(
    "Research prototype only. "
    "Not intended for clinical diagnosis or treatment decisions."
)

# ---------------- HEADER ----------------

st.markdown("""
<div class="hero">
    <h1>MedLens</h1>
    <p>Three-stage kidney injury and clinical outcome prediction framework</p>
    <p>Logistic Regression | Clinical Research | Model Explainability</p>
</div>
""", unsafe_allow_html=True)

st.warning(
    "MedLens is an educational research prototype. "
    "Predictions are model scores, not validated clinical risks."
)

# ---------------- HELPER FUNCTIONS ----------------

def show_metrics(data):
    display_columns = {
        "target": "Prediction target",
        "roc_auc": "ROC-AUC",
        "average_precision": "Average Precision",
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1-score",
        "brier": "Brier score"
    }

    table = data[list(display_columns.keys())].copy()
    table["target"] = table["target"].map(LABELS)
    table = table.rename(columns=display_columns)

    st.dataframe(
        table.round(3),
        use_container_width=True,
        hide_index=True
    )


def show_confusion(row):
    st.markdown("#### Confusion Matrix")

    matrix = pd.DataFrame(
        [
            [int(row["tn"]), int(row["fp"])],
            [int(row["fn"]), int(row["tp"])]
        ],
        index=["Actual Negative", "Actual Positive"],
        columns=["Predicted Negative", "Predicted Positive"]
    )

    st.dataframe(matrix, use_container_width=True)


def show_prediction_form(targets, stage_key):
    first_spec = json.loads(
        (ROOT / "models" / f"{targets[0]}.json").read_text()
    )

    st.markdown("### Patient input parameters")
    st.caption(
        "Enter the available input values. "
        "Defaults are illustrative training-set medians or modes."
    )

    values = {}

    with st.form("prediction_" + stage_key):

        columns = st.columns(3)

        for i, feature in enumerate(first_spec["features"]):
            with columns[i % 3]:

                default = first_spec["example"][feature]

                if feature in first_spec["categorical"]:

                    options = first_spec["options"][feature]

                    default_index = options.index(default)

                    values[feature] = st.selectbox(
                        feature.replace("_", " ").title(),
                        options,
                        index=default_index
                    )

                else:
                    values[feature] = st.number_input(
                        feature.replace("_", " ").title(),
                        value=float(default),
                        format="%.4f"
                    )

        submitted = st.form_submit_button(
            "Generate Predictions",
            type="primary",
            use_container_width=True
        )

    if submitted:

        st.markdown("### Prediction results")

        for target in targets:

            output = predict(target, values)

            label = LABELS[target]

            score = output["score"]
            threshold = output["threshold"]
            prediction = output["prediction"]

            with st.container(border=True):

                left, right = st.columns([2, 1])

                with left:
                    st.subheader(label)

                    st.metric(
                        "Model score",
                        f"{score:.2%}"
                    )

                    st.progress(min(max(score, 0.0), 1.0))

                    st.caption(
                        "This score is not a calibrated clinical probability."
                    )

                with right:

                    if prediction == 1:
                        st.error("Positive model classification")
                    else:
                        st.success("Negative model classification")

                    st.write(
                        f"Decision threshold: {threshold:.3f}"
                    )


def stage_page(stage_name):

    data = results[results["stage"] == stage_name].copy()

    targets = data["target"].tolist()

    st.header(stage_name)

    st.caption(
        "Review model performance or run an illustrative prediction."
    )

    performance_tab, prediction_tab = st.tabs(
        ["Model Performance", "Run Prediction"]
    )

    with performance_tab:

        st.markdown("### Evaluation metrics")

        show_metrics(data)

        st.markdown("### Individual model results")

        for _, row in data.iterrows():

            with st.expander(
                LABELS[row["target"]] + " — Detailed evaluation"
            ):

                c1, c2, c3, c4 = st.columns(4)

                c1.metric("ROC-AUC", f"{row['roc_auc']:.3f}")
                c2.metric("Precision", f"{row['precision']:.3f}")
                c3.metric("Recall", f"{row['recall']:.3f}")
                c4.metric("F1-score", f"{row['f1']:.3f}")

                show_confusion(row)

                st.write(
                    f"Classification threshold: "
                    f"{row['threshold']:.4f}"
                )

    with prediction_tab:

        show_prediction_form(targets, stage_name)


# ---------------- OVERVIEW ----------------

if page == "Overview":

    st.subheader("Project Overview")

    st.write(
        "MedLens explores three independent clinical prediction "
        "contexts using Logistic Regression."
    )

    cards = st.columns(3)

    stage_info = [
        ("Stage 1", "Early AKI", "VitalDB", "1 - Early AKI"),
        ("Stage 2", "AKI Complications", "KAT-AKI", "2 - AKI complications"),
        ("Stage 3", "CRRT Mortality", "CRRT cohort", "3 - CRRT mortality")
    ]

    for col, (number, title, cohort, key) in zip(cards, stage_info):

        subset = results[results["stage"] == key]

        with col:
            with st.container(border=True):

                st.markdown(f"### {number}")
                st.subheader(title)
                st.caption(cohort)

                st.metric(
                    "Models",
                    len(subset)
                )

                st.metric(
                    "Highest ROC-AUC",
                    f"{subset['roc_auc'].max():.3f}"
                )

                st.write(
                    f"Prediction tasks: {len(subset)}"
                )

    st.divider()

    st.subheader("Overall Model Comparison")

    show_metrics(results)

    st.subheader("ROC-AUC Comparison")

    chart_data = results[
        ["target", "roc_auc"]
    ].copy()

    chart_data["target"] = chart_data["target"].map(LABELS)

    st.bar_chart(
        chart_data.set_index("target")
    )

    st.subheader("Explore a clinical stage")

    for title, stage_key in list(STAGES.items())[1:]:

        if st.button(
            f"Open {title}",
            use_container_width=True
        ):
            st.session_state["selected_stage"] = title
            st.rerun()

    if "selected_stage" in st.session_state:
        selected = st.session_state["selected_stage"]
        stage_page(STAGES[selected])


# ---------------- STAGE PAGES ----------------

elif page in STAGES:

    stage_page(STAGES[page])
