import math
import pickle
from typing import Dict, Optional

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline as SKPipeline
from sklearn.preprocessing import OneHotEncoder

try:
    import joblib  # type: ignore
except Exception:  # pragma: no cover - joblib may not be installed
    joblib = None  # type: ignore


MODEL_PATH = "model.pkl"

MODEL_FEATURES = [
    "no_of_trainings",
    "age_log",
    "age",
    "previous_year_rating",
    "length_of_service_log",
    "length_of_service",
    "awards_won",
    "avg_training_score_log",
    "avg_training_score",
    "department_Finance",
    "department_HR",
    "department_Legal",
    "department_Operations",
    "department_Procurement",
    "department_R&D",
    "department_Sales & Marketing",
    "department_Technology",
    "region_region_10",
    "region_region_11",
    "region_region_12",
    "region_region_13",
    "region_region_14",
    "region_region_15",
    "region_region_16",
    "region_region_17",
    "region_region_18",
    "region_region_19",
    "region_region_2",
    "region_region_20",
    "region_region_21",
    "region_region_22",
    "region_region_23",
    "region_region_24",
    "region_region_25",
    "region_region_26",
    "region_region_27",
    "region_region_28",
    "region_region_29",
    "region_region_3",
    "region_region_30",
    "region_region_31",
    "region_region_32",
    "region_region_33",
    "region_region_34",
    "region_region_4",
    "region_region_5",
    "region_region_6",
    "region_region_7",
    "region_region_8",
    "region_region_9",
    "education_Below Secondary",
    "education_Master's & above",
    "gender_m",
    "recruitment_channel_referred",
    "recruitment_channel_sourcing",
]

DEPARTMENT_OPTIONS = [
    "Finance",
    "Operations",
    "Procurement",
    "Sales & Marketing",
    "Technology",
    "HR / Others",
]

REGION_OPTIONS = [
    "region_2",
    "region_4",
    "region_7",
    "region_13",
    "region_15",
    "region_22",
    "region_23",
    "region_27",
    "region_28",
    "region_31",
]

EDUCATION_OPTIONS = [
    "Bachelor's & below",
    "Master's & above",
]

GENDER_OPTIONS = ["Male", "Female"]

RECRUITMENT_OPTIONS = ["other", "referred", "sourcing"]

DATA_PATH = "employee_promotion.csv"

FALLBACK_NUMERIC_FEATURES = [
    "no_of_trainings",
    "age",
    "previous_year_rating",
    "length_of_service",
    "awards_won",
    "avg_training_score",
]

FALLBACK_CATEGORICAL_FEATURES = [
    "department",
    "region",
    "education",
    "gender",
    "recruitment_channel",
]


def inject_custom_css() -> None:
    gradient_background = """
    <style>
        .stApp {
            background: #020617;
            color: #f9fafb;
        }
        html, body, p, label, span, div {
            color: #e5e7eb;
        }
        section.main > div {
            padding-top: 1rem;
        }
        .stSidebar {
            background: linear-gradient(180deg, rgba(15, 23, 42, 0.96), rgba(15, 23, 42, 0.98));
        }
        .sidebar-nav-label {
            font-size: 0.8rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #e5e7eb;
            margin-bottom: 0.2rem;
        }
        .sidebar-subtext {
            font-size: 0.75rem;
            color: #d1d5db;
            margin-top: 0.2rem;
        }
        .stat-card {
            padding: 1.2rem 1.4rem;
            border-radius: 0.9rem;
            background: rgba(15, 23, 42, 0.9);
            border: 1px solid rgba(148, 163, 184, 0.35);
            box-shadow: 0 18px 45px rgba(15, 23, 42, 0.9);
            color: #f9fafb;
        }
        .highlight-positive {
            background: linear-gradient(135deg, rgba(22, 163, 74, 0.3), rgba(22, 163, 74, 0.08));
            border-color: rgba(34, 197, 94, 0.7) !important;
        }
        .highlight-negative {
            background: linear-gradient(135deg, rgba(220, 38, 38, 0.3), rgba(220, 38, 38, 0.08));
            border-color: rgba(248, 113, 113, 0.7) !important;
        }
        .pill {
            display: inline-flex;
            align-items: center;
            padding: 0.15rem 0.55rem;
            border-radius: 999px;
            font-size: 0.7rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-weight: 600;
            background: rgba(148, 163, 184, 0.14);
            border: 1px solid rgba(148, 163, 184, 0.4);
            color: #e5e7eb;
        }
        .prob-bar-outer {
            width: 100%;
            height: 0.9rem;
            border-radius: 999px;
            background: rgba(15, 23, 42, 0.9);
            border: 1px solid rgba(55, 65, 81, 0.8);
            overflow: hidden;
        }
        .prob-bar-inner {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #22c55e, #a3e635);
            transition: width 0.3s ease-out;
        }
        .kpi-chip {
            display: inline-flex;
            align-items: center;
            gap: 0.3rem;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            border: 1px solid rgba(148, 163, 184, 0.5);
            font-size: 0.72rem;
            color: #e5e7eb;
            background: rgba(15, 23, 42, 0.92);
        }
        .kpi-dot {
            width: 0.5rem;
            height: 0.5rem;
            border-radius: 999px;
            background: linear-gradient(135deg, #22c55e, #a3e635);
        }
        /* Improve visibility of Streamlit alerts and form labels on dark background */
        .stAlert {
            background-color: #111827 !important;
            color: #f9fafb !important;
            border: 1px solid #fbbf24 !important;
        }
        .stAlert p {
            color: #f9fafb !important;
        }
        label {
            font-weight: 500;
            color: #e5e7eb !important;
        }
        .field-label-critical {
            font-weight: 600;
            color: #ef4444 !important;
            font-size: 0.9rem;
            margin-bottom: 0.15rem;
            display: block;
        }
        /* Style custom radio-based pseudo dropdowns */
        .choice-label {
            font-weight: 600;
            color: #ef4444 !important;
            font-size: 0.9rem;
            margin-bottom: 0.15rem;
        }
        div[data-testid="stRadio"] label {
            color: #ef4444 !important;
            font-weight: 600 !important;
        }
    </style>
    """
    st.markdown(gradient_background, unsafe_allow_html=True)


@st.cache_resource(show_spinner=True)
def load_model(path: str = MODEL_PATH):
    # 1) Try loading as an EvalML pipeline
    try:
        from evalml.pipelines import PipelineBase as EvalMLPipelineBase

        try:
            return EvalMLPipelineBase.load(path)
        except Exception:
            pass
    except Exception:
        pass

    # 2) Fallback: try joblib (e.g., scikit‑learn estimator)
    if joblib is not None:
        try:
            return joblib.load(path)
        except Exception:
            pass

    # 3) Fallback: plain pickle
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception:
        pass

    return None


@st.cache_resource(show_spinner=True)
def get_fallback_model(path: str = DATA_PATH) -> Optional[SKPipeline]:
    try:
        df = pd.read_csv(path)
    except Exception:
        return None

    required = FALLBACK_NUMERIC_FEATURES + FALLBACK_CATEGORICAL_FEATURES + ["is_promoted"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        return None

    df = df.dropna(subset=required)

    X = df[FALLBACK_NUMERIC_FEATURES + FALLBACK_CATEGORICAL_FEATURES].copy()
    y = df["is_promoted"].astype(int)

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                FALLBACK_CATEGORICAL_FEATURES,
            )
        ],
        remainder="passthrough",
    )

    clf = LogisticRegression(max_iter=1000)
    model = SKPipeline(steps=[("pre", preprocessor), ("clf", clf)])
    model.fit(X, y)
    return model


def build_feature_vector(
    no_of_trainings: int,
    age: int,
    previous_year_rating: float,
    length_of_service: int,
    awards_won: bool,
    avg_training_score: int,
    department: str,
    region: str,
    education: str,
    gender: str,
    recruitment_channel: str,
) -> pd.DataFrame:
    features: Dict[str, float] = {name: 0.0 for name in MODEL_FEATURES}

    age_log = math.log1p(age)
    length_of_service_log = math.log1p(length_of_service)
    avg_training_score_log = math.log1p(avg_training_score)

    features["no_of_trainings"] = float(no_of_trainings)
    features["age"] = float(age)
    features["age_log"] = age_log
    features["previous_year_rating"] = float(previous_year_rating)
    features["length_of_service"] = float(length_of_service)
    features["length_of_service_log"] = length_of_service_log
    features["awards_won"] = 1.0 if awards_won else 0.0
    features["avg_training_score"] = float(avg_training_score)
    features["avg_training_score_log"] = avg_training_score_log

    dept_feature = f"department_{department}" if department != "HR / Others" else None
    if dept_feature in features:
        features[dept_feature] = True

    region_feature = f"region_{region}"
    if region_feature in features:
        features[region_feature] = True

    if education == "Master's & above":
        features["education_Master's & above"] = True
    elif education == "Bachelor's & below":
        # The training data had a separate dummy for "education_Below Secondary"
        # but since we used `drop_first=True` during encoding, this base category
        # is implicitly represented by all education_* flags being False.
        pass

    if gender == "Male":
        features["gender_m"] = True

    if recruitment_channel == "referred":
        features["recruitment_channel_referred"] = True
    elif recruitment_channel == "sourcing":
        features["recruitment_channel_sourcing"] = True

    df = pd.DataFrame([features], columns=MODEL_FEATURES)

    # Ensure boolean dtypes for one‑hot and flag columns to match training pipeline
    bool_cols = [
        col
        for col in df.columns
        if col.startswith("department_")
        or col.startswith("region_")
        or col.startswith("education_")
        or col.startswith("gender_")
        or col.startswith("recruitment_channel_")
        or col == "awards_won"
    ]
    for col in bool_cols:
        if col in df.columns:
            df[col] = df[col].astype(bool)

    return df


def score_single_profile(
    model,
    feature_df: pd.DataFrame,
    raw_profile: Optional[Dict[str, object]] = None,
) -> Dict[str, Optional[float]]:
    prob_promoted: Optional[float] = None
    label: Optional[int] = None

    # First, try the primary (EvalML) model on the engineered features
    if model is not None:
        try:
            proba_df = model.predict_proba(feature_df)
            if isinstance(proba_df, pd.DataFrame):
                if 1 in proba_df.columns:
                    prob_promoted = float(proba_df[1].iloc[0])
                else:
                    prob_promoted = float(proba_df.max(axis=1).iloc[0])
            else:
                prob_promoted = float(np.asarray(proba_df)[0, -1])
        except Exception:
            prob_promoted = None

        try:
            preds = model.predict(feature_df)
            label = int(getattr(preds, "iloc", lambda *_args, **_kwargs: preds[0])(0))
        except Exception:
            label = None

    # If EvalML model could not produce a result, fall back to a sklearn model
    if (prob_promoted is None or label is None) and raw_profile is not None:
        fb_model = get_fallback_model()
        if fb_model is not None:
            try:
                X_raw = pd.DataFrame([raw_profile])
                proba = fb_model.predict_proba(X_raw)
                prob_promoted = float(proba[0, 1])
                label = int(fb_model.predict(X_raw)[0])
            except Exception:
                pass

    return {"prob_promoted": prob_promoted, "label": label}


def render_header() -> None:
    st.markdown(
        "<div class='pill'>HR PROMOTION STUDIO</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<h2 style='margin-top: 0.4rem;'>Data‑Driven Employee Promotion Evaluation</h2>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p style='color:#9ca3af;max-width:720px;'>"
        "Interactively simulate promotion decisions using your trained machine learning model. "
        "Fine‑tune employee attributes, compare scenarios side‑by‑side, and explore how profile changes "
        "impact promotion likelihood in real time."
        "</p>",
        unsafe_allow_html=True,
    )


def choice_group(label: str, options: list[str], default_index: int, key: str) -> str:
    st.markdown(
        f"<div class='choice-label'>{label}</div>",
        unsafe_allow_html=True,
    )
    return st.radio(
        "",
        options,
        index=default_index,
        key=key,
        label_visibility="collapsed",
    )


def page_promotion_simulator(model) -> None:
    st.subheader("Promotion Eligibility Simulator")
    st.caption(
        "Configure an employee profile on the left and see the predicted promotion likelihood update instantly."
    )

    col_form, col_result = st.columns([1.1, 0.9])

    with col_form:
        st.markdown("#### Employee Profile")
        c1, c2 = st.columns(2)

        with c1:
            department = choice_group(
                "Department", DEPARTMENT_OPTIONS, default_index=3, key="main_department"
            )
            region = choice_group(
                "Region", REGION_OPTIONS, default_index=2, key="main_region"
            )
            gender = choice_group(
                "Gender", GENDER_OPTIONS, default_index=0, key="main_gender"
            )
            recruitment = choice_group(
                "Recruitment Channel",
                RECRUITMENT_OPTIONS,
                default_index=2,
                key="main_recruitment",
            )

        with c2:
            no_of_trainings = st.slider("Number of Trainings", 1, 10, 2)
            age = st.slider("Age", 20, 60, 32)
            previous_year_rating = st.slider(
                "Previous Year Rating", 1.0, 5.0, 3.0, step=0.5
            )
            avg_training_score = st.slider("Average Training Score", 0, 100, 65)
            education = choice_group(
                "Highest Education",
                EDUCATION_OPTIONS,
                default_index=0,
                key="main_education",
            )

        col_num1, col_num2 = st.columns(2)
        with col_num1:
            length_of_service = st.slider("Length of Service (years)", 1, 40, 7)
        with col_num2:
            awards_won = st.checkbox("Has received an award", value=False)

        raw_profile = {
            "department": department,
            "region": region,
            "education": education,
            "gender": gender,
            "recruitment_channel": recruitment,
            "no_of_trainings": no_of_trainings,
            "age": age,
            "previous_year_rating": previous_year_rating,
            "length_of_service": length_of_service,
            "awards_won": int(awards_won),
            "avg_training_score": avg_training_score,
        }

        feature_df = build_feature_vector(
            no_of_trainings=no_of_trainings,
            age=age,
            previous_year_rating=previous_year_rating,
            length_of_service=length_of_service,
            awards_won=awards_won,
            avg_training_score=avg_training_score,
            department=department,
            region=region,
            education=education,
            gender=gender,
            recruitment_channel=recruitment,
        )

    with col_result:
        st.markdown("#### Model Decision")
        results = score_single_profile(model, feature_df, raw_profile)
        prob = results["prob_promoted"]
        label = results["label"]

        if prob is None or label is None:
            st.error(
                "The model could not generate a prediction for this profile. "
                "Please try adjusting the inputs."
            )
            return

        probability = float(prob)
        pct = int(round(probability * 100))
        decision_positive = label == 1

        decision_text = "Promoted" if decision_positive else "Not Promoted"

        # Use native Streamlit components for clarity and reliability
        if decision_positive:
            st.success(f"**Predicted outcome: {decision_text}**")
        else:
            st.warning(f"**Predicted outcome: {decision_text}**")

        st.metric("Promotion probability", f"{pct} %")

        st.markdown("##### Feature Snapshot")
        summary_cols = st.columns(3)
        with summary_cols[0]:
            st.metric("Trainings", no_of_trainings)
            st.metric("Awards Won", "Yes" if awards_won else "No")
        with summary_cols[1]:
            st.metric("Age", age)
            st.metric("Length of Service", f"{length_of_service} yrs")
        with summary_cols[2]:
            st.metric("Prev. Rating", previous_year_rating)
            st.metric("Training Score", avg_training_score)


def page_scenario_explorer(model) -> None:
    st.subheader("Scenario Explorer")
    st.caption(
        "Compare two what‑if employee profiles side‑by‑side to understand how changes in attributes "
        "influence promotion decisions."
    )

    col_a, col_b = st.columns(2)

    def render_profile(label: str, default_delta: int) -> Dict[str, Optional[float]]:
        st.markdown(f"#### {label}")
        st.markdown(
            "<p style='color:#9ca3af;font-size:0.8rem;'>"
            "Adjust sliders to create a scenario. The model will recompute predictions automatically."
            "</p>",
            unsafe_allow_html=True,
        )

        base_age = 32 + default_delta
        base_training_score = 65 + default_delta * 2
        base_service = 7 + default_delta

        department = choice_group(
            "Department",
            DEPARTMENT_OPTIONS,
            default_index=3 if default_delta >= 0 else 0,
            key=f"{label}_department",
        )
        region = choice_group(
            "Region",
            REGION_OPTIONS,
            default_index=2,
            key=f"{label}_region",
        )
        education = choice_group(
            "Highest Education",
            EDUCATION_OPTIONS,
            default_index=0 if default_delta <= 0 else 1,
            key=f"{label}_edu",
        )
        gender = choice_group(
            "Gender",
            GENDER_OPTIONS,
            default_index=0,
            key=f"{label}_gender",
        )

        no_of_trainings = st.slider(
            "Number of Trainings",
            1,
            10,
            2 if default_delta <= 0 else 4,
            key=f"{label}_trainings",
        )
        age = st.slider(
            "Age",
            20,
            60,
            int(base_age),
            key=f"{label}_age",
        )
        previous_year_rating = st.slider(
            "Previous Year Rating",
            1.0,
            5.0,
            3.0 if default_delta <= 0 else 4.0,
            step=0.5,
            key=f"{label}_rating",
        )
        length_of_service = st.slider(
            "Length of Service (years)",
            1,
            40,
            int(base_service),
            key=f"{label}_service",
        )
        awards_won = st.checkbox(
            "Has received an award",
            value=default_delta > 0,
            key=f"{label}_awards",
        )
        avg_training_score = st.slider(
            "Average Training Score",
            0,
            100,
            int(base_training_score),
            key=f"{label}_score",
        )
        recruitment = choice_group(
            "Recruitment Channel",
            RECRUITMENT_OPTIONS,
            default_index=2,
            key=f"{label}_recruit",
        )

        raw_profile = {
            "department": department,
            "region": region,
            "education": education,
            "gender": gender,
            "recruitment_channel": recruitment,
            "no_of_trainings": no_of_trainings,
            "age": age,
            "previous_year_rating": previous_year_rating,
            "length_of_service": length_of_service,
            "awards_won": int(awards_won),
            "avg_training_score": avg_training_score,
        }

        feature_df = build_feature_vector(
            no_of_trainings=no_of_trainings,
            age=age,
            previous_year_rating=previous_year_rating,
            length_of_service=length_of_service,
            awards_won=awards_won,
            avg_training_score=avg_training_score,
            department=department,
            region=region,
            education=education,
            gender=gender,
            recruitment_channel=recruitment,
        )

        results = score_single_profile(model, feature_df, raw_profile)
        prob = results["prob_promoted"] or 0.0
        label_val = results["label"]
        pct = int(round(prob * 100))
        decision_positive = (label_val == 1) if label_val is not None else prob >= 0.5

        decision_text = (
            "Promotion Recommended" if decision_positive else "Promotion Not Recommended"
        )
        decision_color = "#22c55e" if decision_positive else "#f97316"

        st.markdown("---")
        st.markdown(
            f"""
            <div class="stat-card" style="margin-top:0.4rem;">
                <div style="font-size:0.75rem;text-transform:uppercase;letter-spacing:0.08em;color:#9ca3af;">
                    Scenario Outcome
                </div>
                <div style="margin-top:0.25rem;font-weight:600;color:{decision_color};">
                    {decision_text}
                </div>
                <div style="margin-top:0.4rem;font-size:0.75rem;color:#9ca3af;text-transform:uppercase;letter-spacing:0.12em;">
                    Promotion Probability
                </div>
                <div style="margin-top:0.1rem;display:flex;align-items:baseline;gap:0.35rem;">
                    <div style="font-size:1.6rem;font-weight:700;">{pct}</div>
                    <div style="font-size:0.95rem;color:#9ca3af;">%</div>
                </div>
                <div style="margin-top:0.35rem;" class="prob-bar-outer">
                    <div class="prob-bar-inner" style="width:{pct}%;"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        return {"prob": prob, "label": label_val}

    if model is None:
        st.warning(
            "The prediction model is not available in this environment. "
            "Load a trained model to compare scenarios."
        )
        return

    with col_a:
        result_a = render_profile("Scenario A", default_delta=-2)
    with col_b:
        result_b = render_profile("Scenario B", default_delta=2)

    st.markdown("---")
    st.markdown("#### Scenario Comparison")

    if result_a["prob"] is None or result_b["prob"] is None:
        st.info("The model could not compute probabilities for at least one scenario.")
        return

    diff = (result_b["prob"] - result_a["prob"]) * 100
    trend = "higher" if diff >= 0 else "lower"
    diff_abs = abs(diff)

    col_diff, _ = st.columns([1, 1])
    with col_diff:
        st.markdown(
            f"**Scenario B** has a **{diff_abs:.1f} percentage point {trend}** promotion probability than **Scenario A**."
        )


def page_about() -> None:
    st.subheader("About this App")
    st.markdown(
        """
        This interactive dashboard wraps your HR promotion prediction model into an
        explorable experience:

        - **Promotion Simulator**: craft a detailed employee profile and see promotion
          likelihood and model decisions update in real time.
        - **Scenario Explorer**: run side‑by‑side what‑if analyses to understand how
          changing skills, experience, and performance metrics impacts promotion chances.
        - **Data Explorer**: interactively slice and visualize the underlying HR dataset.

        Use the left‑hand navigation to switch between pages and experiment with different
        employee scenarios and data slices.
        """
    )


@st.cache_data(show_spinner=True)
def load_hr_data(path: str = DATA_PATH) -> Optional[pd.DataFrame]:
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        return None
    except Exception:
        return None

    for col in [
        "no_of_trainings",
        "age",
        "previous_year_rating",
        "length_of_service",
        "awards_won",
        "avg_training_score",
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def page_data_explorer() -> None:
    st.subheader("Promotion Dataset Explorer")
    st.caption(
        "Visually explore the underlying HR dataset, slice it by department and other attributes, "
        "and inspect distributions behind the promotion model."
    )

    df = load_hr_data()
    if df is None:
        st.warning(
            "Could not load the dataset for this dashboard. "
            "Ensure the original HR promotion data is available to the app."
        )
        return

    with st.expander("Quick preview", expanded=True):
        top_cols = [
            c
            for c in [
                "employee_id",
                "department",
                "region",
                "education",
                "gender",
                "recruitment_channel",
                "no_of_trainings",
                "age",
                "previous_year_rating",
                "length_of_service",
                "awards_won",
                "avg_training_score",
                "is_promoted",
            ]
            if c in df.columns
        ]
        st.dataframe(df[top_cols].head(50), use_container_width=True, height=260)

    st.markdown("#### Interactive filters")
    col_filters, col_kpis = st.columns([1.3, 1])

    with col_filters:
        dept_values = sorted(df["department"].dropna().unique().tolist()) if "department" in df.columns else []
        region_values = sorted(df["region"].dropna().unique().tolist()) if "region" in df.columns else []

        department = (
            st.multiselect("Department", dept_values, default=dept_values)
            if dept_values
            else []
        )
        region = (
            st.multiselect("Region", region_values, default=region_values)
            if region_values
            else []
        )

        min_age, max_age = (int(df["age"].min()), int(df["age"].max())) if "age" in df.columns else (20, 60)
        age_range = st.slider("Age range", min_age, max_age, (min_age, max_age))

        filtered = df.copy()
        if department:
            filtered = filtered[filtered["department"].isin(department)]
        if region:
            filtered = filtered[filtered["region"].isin(region)]
        if "age" in filtered.columns:
            filtered = filtered[
                (filtered["age"] >= age_range[0]) & (filtered["age"] <= age_range[1])
            ]

    with col_kpis:
        st.markdown(
            "<div class='kpi-chip'>"
            "<span class='kpi-dot'></span>"
            "<span>Overview for current slice</span>"
            "</div>",
            unsafe_allow_html=True,
        )
        st.markdown("")

        total = len(filtered)
        promoted_rate = (
            float(filtered["is_promoted"].mean()) * 100
            if "is_promoted" in filtered.columns and total > 0
            else 0.0
        )
        avg_score = (
            float(filtered["avg_training_score"].mean())
            if "avg_training_score" in filtered.columns and total > 0
            else 0.0
        )

        k1, k2, k3 = st.columns(3)
        with k1:
            st.metric("Employees in slice", f"{total:,}")
        with k2:
            st.metric("Promotion rate", f"{promoted_rate:0.1f} %")
        with k3:
            st.metric("Avg. training score", f"{avg_score:0.1f}")

    st.markdown("#### Distributions")
    col_hist1, col_hist2 = st.columns(2)

    if "avg_training_score" in filtered.columns:
        with col_hist1:
            st.markdown("**Average Training Score vs Promotion**")
            st.bar_chart(
                filtered.groupby("is_promoted")["avg_training_score"]
                .mean()
                .rename({0: "Not Promoted", 1: "Promoted"})
            )

    if "previous_year_rating" in filtered.columns:
        with col_hist2:
            st.markdown("**Previous Year Rating distribution**")
            st.histogram_chart = st.bar_chart(
                filtered["previous_year_rating"].value_counts().sort_index()
            )

    st.markdown("#### Department‑level view")
    if {"department", "is_promoted"} <= set(filtered.columns):
        dept_summary = (
            filtered.groupby("department")["is_promoted"]
            .mean()
            .sort_values(ascending=False)
            * 100
        )
        st.bar_chart(dept_summary)


def main() -> None:
    st.set_page_config(
        page_title="HR Promotion Prediction Studio",
        page_icon="✅",
        layout="wide",
    )
    inject_custom_css()

    model = load_model()

    render_header()

    with st.sidebar:
        st.markdown("<div class='sidebar-nav-label'>Navigation</div>", unsafe_allow_html=True)
        page = st.radio(
            "Go to",
            ["Promotion Simulator", "Scenario Explorer", "Data Explorer", "About"],
            label_visibility="collapsed",
        )
        st.markdown("---")
        st.markdown(
            "<div class='sidebar-subtext'>"
            "Use the pages above to simulate promotions, compare scenarios, "
            "and explore the HR dataset."
            "</div>",
            unsafe_allow_html=True,
        )

    if page == "Promotion Simulator":
        page_promotion_simulator(model)
    elif page == "Scenario Explorer":
        page_scenario_explorer(model)
    elif page == "Data Explorer":
        page_data_explorer()
    else:
        page_about()


if __name__ == "__main__":
    main()

