import streamlit as st
import pandas as pd
import joblib

# PAGE CONFIG

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="centered"
)

# LOAD MODELS
rf_model = joblib.load("random_forest.pkl")
dt_model = joblib.load("decision_tree.pkl")
xgb_model = joblib.load("xgboost.pkl")

models = {
    "Random Forest": rf_model,
    "Decision Tree": dt_model,
    "XGBoost": xgb_model
}

# TITLE

st.title("🎓 Student Performance Prediction System")
st.write("Fill in all student details below and click Predict.")
st.divider()

# =========================
# INPUT FORM (FIXED)
# =========================
with st.form("student_form"):

    model_choice = st.selectbox(
        "Choose Model",
        ["Random Forest", "Decision Tree", "XGBoost"]
    )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📋 Personal Info")

        age = st.number_input("Age", min_value=10, max_value=25, value=17)
        gender = st.selectbox("Gender", ["Male", "Female"])

        ethnicity = st.selectbox(
            "Ethnicity",
            ["Asian", "Black", "Hispanic", "White", "Other"]
        )

        parental_education = st.selectbox(
            "Parental Education Level",
            ["High School", "Some College", "Bachelor's Degree", "Master's Degree", "PhD"]
        )

        family_income = st.selectbox("Family Income", ["Low", "Medium", "High"])
        school_type = st.selectbox("School Type", ["Public", "Private"])
        school_region = st.selectbox("School Region", ["Urban", "Suburban", "Rural"])

    with col2:
        st.subheader("📚 Academic & Lifestyle")

        study_hours = st.slider("Study Hours Per Week", 0, 40, 10)
        attendance = st.slider("Attendance Rate (%)", 0, 100, 75)

        extracurricular = st.selectbox("Extracurricular Activities", ["Yes", "No"])
        sports = st.selectbox("Sports Participation", ["Yes", "No"])

        tutoring_sessions = st.number_input(
            "Tutoring Sessions (per month)", min_value=0, max_value=20, value=2
        )

        parental_involvement = st.selectbox(
            "Parental Involvement", ["Low", "Medium", "High"]
        )

        internet_access = st.selectbox("Internet Access at Home", ["Yes", "No"])
        has_laptop = st.selectbox("Has Laptop", ["Yes", "No"])

        sleep_hours = st.slider("Sleep Hours Per Night", 3, 12, 7)
        stress_level = st.selectbox("Stress Level", ["Low", "Medium", "High"])
        motivation_score = st.slider("Motivation Score (1-10)", 1, 10, 5)

    submitted = st.form_submit_button(
        "🔍 Predict Performance",
        use_container_width=True
    )

# =========================
# PREDICTION
# =========================
if submitted:

    gender_map = {"Female": 0, "Male": 1}
    yes_no_map = {"No": 0, "Yes": 1}
    low_med_high_map = {"High": 0, "Low": 1, "Medium": 2}

    parental_edu_map = {
        "Bachelor's Degree": 0,
        "High School": 1,
        "Master's Degree": 2,
        "PhD": 3,
        "Some College": 4
    }

    ethnicity_map = {
        "Asian": 0, "Black": 1, "Hispanic": 2, "Other": 3, "White": 4
    }

    school_type_map = {"Private": 0, "Public": 1}
    school_region_map = {"Rural": 0, "Suburban": 1, "Urban": 2}

    input_data = pd.DataFrame([{
        "age": age,
        "gender": gender_map[gender],
        "ethnicity": ethnicity_map[ethnicity],
        "parental_education": parental_edu_map[parental_education],
        "family_income": low_med_high_map[family_income],
        "school_type": school_type_map[school_type],
        "school_region": school_region_map[school_region],
        "study_hours_per_week": study_hours,
        "attendance_rate": attendance,
        "extracurricular_activities": yes_no_map[extracurricular],
        "sports_participation": yes_no_map[sports],
        "tutoring_sessions": tutoring_sessions,
        "parental_involvement": low_med_high_map[parental_involvement],
        "internet_access": yes_no_map[internet_access],
        "has_laptop": yes_no_map[has_laptop],
        "sleep_hours": sleep_hours,
        "stress_level": low_med_high_map[stress_level],
        "motivation_score": motivation_score,
    }])

    # SELECT MODEL
    selected_model = models[model_choice]

    prediction = selected_model.predict(input_data)[0]
    probability = selected_model.predict_proba(input_data)[0]

    pass_pct = round(probability[1] * 100, 2)
    fail_pct = round(probability[0] * 100, 2)

    # OUTPUT
    st.divider()
    st.subheader("📊 Prediction Result")

    st.info(f"Selected Model: {model_choice}")

    if prediction == 1:
        st.success(f"✅ PASS — {pass_pct}% confidence")
    else:
        st.error(f"❌ FAIL — {fail_pct}% confidence")

    c1, c2 = st.columns(2)
    c1.metric("Pass Probability", f"{pass_pct}%")
    c2.metric("Fail Probability", f"{fail_pct}%")

    st.progress(int(pass_pct))

    with st.expander("🔎 View Encoded Inputs"):
        st.dataframe(input_data)