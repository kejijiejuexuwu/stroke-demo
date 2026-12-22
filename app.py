"""
Stroke-Status Classification Demo: Unweighted vs Class-Weighted Models
Research demonstration for the WQD7025 project
"The Effect of Class Weighting on the Performance of Machine Learning Models
for Stroke Prediction"
Author: HE SHAN (23054289)

Run with:  streamlit run app.py
"""

from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).parent
MODEL_DIR = APP_DIR / "models"
THRESHOLD = 0.50  # the same fixed decision threshold as in the study

PREDICTORS = [
    "age",
    "sex",
    "race_ethnicity",
    "education",
    "hypertension",
    "high_cholesterol",
    "coronary_heart_disease",
    "heart_attack",
    "diabetes",
    "bmi_category",
    "smoking_status",
]
ALGORITHMS = {
    "Logistic Regression": "LR",
    "Decision Tree": "DT",
    "Random Forest": "RF",
}
DATASETS = {"NHANES 2011–2023": ("NHANES", 80), "2024 NHIS": ("NHIS", 85)}
YES_NO = {"No": 0, "Yes": 1}


@st.cache_resource
def load_model(dataset: str, algorithm: str, setting: str):
    """Load one saved pipeline (preprocessing + classifier) from models/."""
    return joblib.load(MODEL_DIR / f"{dataset}_{algorithm}_{setting}.joblib")


@st.cache_data
def load_test_results() -> pd.DataFrame:
    return pd.read_csv(APP_DIR / "results" / "test_results.csv")


def predict(records: pd.DataFrame, dataset: str, algorithm: str) -> pd.DataFrame:
    """Return the stroke probability and class of both models for each record."""
    out = pd.DataFrame(index=records.index)
    for setting in ["Unweighted", "Weighted"]:
        model = load_model(dataset, algorithm, setting)
        prob = model.predict_proba(records[PREDICTORS])[:, 1]
        out[f"{setting} probability"] = prob.round(3)
        out[f"{setting} class"] = [
            "Stroke" if p >= THRESHOLD else "Non-stroke" for p in prob
        ]
    return out


# ---------------------------------------------------------------- page layout
st.set_page_config(page_title="Stroke Class-Weighting Demo", layout="wide")
st.title("Stroke-Status Classification Demo: Unweighted vs Class-Weighted Models")
st.caption(
    "Research demonstration only. The models classify recorded (self-reported) "
    "stroke status "
    "from survey variables. They are not a diagnostic tool and must not be used "
    "for clinical decisions."
)

with st.sidebar:
    st.header("Model settings")
    dataset_label = st.selectbox("Training dataset", list(DATASETS))
    algorithm_label = st.selectbox("Algorithm", list(ALGORITHMS))
    dataset, max_age = DATASETS[dataset_label]
    algorithm = ALGORITHMS[algorithm_label]
    st.markdown(f"Decision threshold: **{THRESHOLD:.2f}** (fixed, as in the study)")
    st.markdown(
        "Both models use the same data split, preprocessing and parameters. "
        "The only difference is `class_weight='balanced'`."
    )

tab_one, tab_batch, tab_perf = st.tabs(
    ["Single person", "Batch file", "Test-set performance"]
)

# ------------------------------------------------------------ tab 1: one person
with tab_one:
    st.subheader("Step 1. Enter the eleven predictors")
    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.slider("Age (years)", 20, max_age, 68)
        sex = st.selectbox("Sex", ["Female", "Male"])
        race = st.selectbox(
            "Race and ethnicity",
            ["NH White", "NH Black", "Hispanic", "NH Asian", "Other or multiple"],
        )
        education = st.selectbox(
            "Education",
            [
                "Less than high school",
                "High school / GED",
                "Some college / AA",
                "College graduate or above",
            ],
            index=1,
        )
    with c2:
        hypertension = st.radio(
            "Ever told high blood pressure", list(YES_NO), index=1, horizontal=True
        )
        cholesterol = st.radio(
            "Ever told high cholesterol", list(YES_NO), index=1, horizontal=True
        )
        diabetes = st.radio(
            "Ever told diabetes", list(YES_NO), index=1, horizontal=True
        )
        chd = st.radio(
            "Ever told coronary heart disease",
            list(YES_NO),
            index=0,
            horizontal=True,
        )
    with c3:
        heart_attack = st.radio(
            "Ever told heart attack", list(YES_NO), index=0, horizontal=True
        )
        bmi = st.selectbox(
            "BMI category",
            ["Underweight", "Healthy weight", "Overweight", "Obese"],
            index=3,
        )
        smoking = st.selectbox(
            "Smoking status",
            [
                "Never smoker",
                "Former smoker",
                "Current some day smoker",
                "Current every day smoker",
            ],
            index=1,
        )

    person = pd.DataFrame(
        [
            {
                "age": age,
                "sex": sex,
                "race_ethnicity": race,
                "education": education,
                "hypertension": YES_NO[hypertension],
                "high_cholesterol": YES_NO[cholesterol],
                "coronary_heart_disease": YES_NO[chd],
                "heart_attack": YES_NO[heart_attack],
                "diabetes": YES_NO[diabetes],
                "bmi_category": bmi,
                "smoking_status": smoking,
            }
        ]
    )

    st.subheader("Step 2. Compare the two models")
    result = predict(person, dataset, algorithm).iloc[0]
    left, right = st.columns(2)
    for col, setting in [(left, "Unweighted"), (right, "Weighted")]:
        with col:
            st.metric(
                f"{setting} {algorithm_label}",
                f"{result[f'{setting} probability']:.3f}",
                help="Predicted probability of recorded stroke",
            )
            label = result[f"{setting} class"]
            (st.error if label == "Stroke" else st.success)(
                f"Classified as: {label}"
            )

    chart_data = pd.DataFrame(
        {
            "Model": ["Unweighted", "Weighted"],
            "Probability": [
                result["Unweighted probability"],
                result["Weighted probability"],
            ],
        }
    )
    bars = (
        alt.Chart(chart_data)
        .mark_bar(size=38)
        .encode(
            x=alt.X(
                "Probability:Q",
                scale=alt.Scale(domain=[0, 1]),
                title="Predicted probability of stroke",
            ),
            y=alt.Y("Model:N", sort=None, title=None),
            color=alt.Color(
                "Model:N",
                scale=alt.Scale(range=["#9e9e9e", "#1f77b4"]),
                legend=None,
            ),
        )
    )
    rule = (
        alt.Chart(pd.DataFrame({"x": [THRESHOLD]}))
        .mark_rule(strokeDash=[6, 4], color="red")
        .encode(x=alt.X("x:Q", title="Predicted probability of stroke"))
    )
    st.altair_chart((bars + rule).properties(height=170), use_container_width=True)
    st.caption(
        "The red dashed line is the 0.50 threshold. Class weighting raises the "
        "predicted probability "
        "of stroke, so more people cross the same threshold."
    )

# --------------------------------------------------------- tab 2: batch upload
with tab_batch:
    st.subheader("Upload a CSV file with the eleven predictor columns")
    st.markdown(
        "Required columns: "
        + ", ".join(f"`{c}`" for c in PREDICTORS)
        + ". Binary conditions use 1 = yes and 0 = no. "
        "Missing values are filled by the saved pipeline."
    )
    example = APP_DIR / "example_batch.csv"
    if example.exists():
        st.download_button(
            "Download an example file",
            example.read_bytes(),
            "example_batch.csv",
            "text/csv",
        )
    uploaded = st.file_uploader("CSV file", type="csv")
    if uploaded is not None:
        data = pd.read_csv(uploaded)
        missing = [c for c in PREDICTORS if c not in data.columns]
        if missing:
            st.error("Missing columns: " + ", ".join(missing))
        else:
            table = pd.concat(
                [data[PREDICTORS], predict(data, dataset, algorithm)], axis=1
            )
            short = [
                "age",
                "sex",
                "hypertension",
                "diabetes",
                "bmi_category",
                "Unweighted probability",
                "Unweighted class",
                "Weighted probability",
                "Weighted class",
            ]
            st.dataframe(
                table[short],
                use_container_width=True,
                column_config={
                    c: st.column_config.NumberColumn(format="%.3f")
                    for c in ["Unweighted probability", "Weighted probability"]
                },
            )
            st.caption(
                "Only five of the eleven predictors are shown here; "
                "the downloaded file contains all columns."
            )
            n_u = (table["Unweighted class"] == "Stroke").sum()
            n_w = (table["Weighted class"] == "Stroke").sum()
            st.info(
                f"Flagged as stroke: {n_u} of {len(table)} by the unweighted model "
                f"and "
                f"{n_w} of {len(table)} by the weighted model."
            )
            st.download_button(
                "Download predictions",
                table.to_csv(index=False).encode(),
                "predictions.csv",
                "text/csv",
            )

# ------------------------------------------------------ tab 3: test performance
with tab_perf:
    st.subheader(f"Held-out test-set results: {dataset_label}")
    res = load_test_results()
    res = res[res.dataset == dataset].copy()
    res["FP per TP"] = [
        f"{fp / tp:.1f}" if tp > 0 else "–" for fp, tp in zip(res.FP, res.TP)
    ]
    res["algorithm"] = res.algorithm.map({v: k for k, v in ALGORITHMS.items()})
    show = res[
        [
            "algorithm",
            "setting",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "TP",
            "FN",
            "FP",
            "TN",
            "FP per TP",
        ]
    ].rename(
        columns={
            "algorithm": "Algorithm",
            "setting": "Setting",
            "accuracy": "Accuracy",
            "precision": "Precision",
            "recall": "Recall",
            "f1": "F1-score",
            "roc_auc": "ROC-AUC",
        }
    )
    st.dataframe(
        show,
        use_container_width=True,
        hide_index=True,
        column_config={
            c: st.column_config.NumberColumn(format="%.3f")
            for c in ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
        },
    )
    st.caption(
        "Results from the study's test set (20% of each dataset, threshold 0.50). "
        "Weighted Logistic Regression finds about 78% of stroke cases "
        "but raises about "
        "8 to 9 false alarms for each stroke case found."
    )
