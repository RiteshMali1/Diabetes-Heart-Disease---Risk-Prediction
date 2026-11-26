import os
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import joblib

# ==============================================================================
# 1. PAGE CONFIGURATION
# ==============================================================================
st.set_page_config(
    page_title="Diabetes / Heart Disease Risk Prediction",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom styling: centered headers, cards, hide sidebar toggle if empty
st.markdown("""
<style>
    [data-testid="stSidebar"] {
        display: none;
    }
    .main-title {
        text-align: center;
        font-size: 2.4rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        text-align: center;
        font-size: 1.1rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border-radius: 10px;
        padding: 15px;
        border: 1px solid #E2E8F0;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 2. CENTERED HEADER (NO LEFT SIDEBAR INFORMATION)
# ==============================================================================
st.markdown('<div class="main-title">Diabetes / Heart Disease Risk Prediction</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Dual-Condition Clinical Risk Assessment powered by Deep Neural Networks</div>', unsafe_allow_html=True)

# ==============================================================================
# 3. LOAD TRAINED MODELS & SCALERS
# ==============================================================================
DIABETES_MODEL_PATH = os.path.join("trained_model", "diabetes_model.keras")
DIABETES_SCALER_PATH = os.path.join("trained_model", "diabetes_scaler.pkl")
DIABETES_FEAT_PATH = os.path.join("trained_model", "diabetes_features.pkl")

HEART_MODEL_PATH = os.path.join("trained_model", "heart_model.keras")
HEART_SCALER_PATH = os.path.join("trained_model", "heart_scaler.pkl")
HEART_FEAT_PATH = os.path.join("trained_model", "heart_features.pkl")

missing_files = []
for p in [DIABETES_MODEL_PATH, DIABETES_SCALER_PATH, HEART_MODEL_PATH, HEART_SCALER_PATH]:
    if not os.path.exists(p):
        missing_files.append(p)

if missing_files:
    st.error("❌ Trained model or scaler artifacts are missing!")
    st.write("Please run the training script in your terminal to generate both models:")
    st.code("python train.py")
    st.stop()

@st.cache_resource
def load_all_artifacts():
    diab_model = tf.keras.models.load_model(DIABETES_MODEL_PATH)
    diab_scaler = joblib.load(DIABETES_SCALER_PATH)
    diab_features = joblib.load(DIABETES_FEAT_PATH) if os.path.exists(DIABETES_FEAT_PATH) else None

    heart_model = tf.keras.models.load_model(HEART_MODEL_PATH)
    heart_scaler = joblib.load(HEART_SCALER_PATH)
    heart_features = joblib.load(HEART_FEAT_PATH) if os.path.exists(HEART_FEAT_PATH) else None

    return (diab_model, diab_scaler, diab_features,
            heart_model, heart_scaler, heart_features)

(diabetes_model, diabetes_scaler, diabetes_features,
 heart_model, heart_scaler, heart_features) = load_all_artifacts()

# ==============================================================================
# 4. PREDICTION TABS (DIABETES & HEART DISEASE SEPARATELY)
# ==============================================================================
tab_diabetes, tab_heart = st.tabs([
    "🩺 Diabetes Risk Prediction",
    "❤️ Heart Disease Risk Prediction"
])

# ------------------------------------------------------------------------------
# TAB 1: DIABETES RISK PREDICTION
# ------------------------------------------------------------------------------
with tab_diabetes:
    st.markdown("### Patient Health Indicators for Diabetes")
    st.caption("Provide the patient's metabolic and diagnostic measurements below to estimate diabetes likelihood.")

    col_d1, col_d2 = st.columns(2)

    with col_d1:
        pregnancies = st.number_input(
            "1. Number of Pregnancies",
            min_value=0, max_value=20, value=1, step=1,
            help="Total number of times pregnant"
        )
        glucose = st.number_input(
            "2. Glucose Level (mg/dL)",
            min_value=40.0, max_value=300.0, value=120.0, step=1.0,
            help="Plasma glucose concentration (Normal fasting: 70-99 mg/dL)"
        )
        blood_pressure = st.number_input(
            "3. Diastolic Blood Pressure (mm Hg)",
            min_value=30.0, max_value=200.0, value=70.0, step=1.0,
            help="Diastolic blood pressure (Normal: 60-80 mm Hg)"
        )
        skin_thickness = st.number_input(
            "4. Skin Fold Thickness (mm)",
            min_value=5.0, max_value=100.0, value=20.0, step=1.0,
            help="Triceps skin fold thickness measure of subcutaneous fat"
        )

    with col_d2:
        insulin = st.number_input(
            "5. 2-Hour Serum Insulin (μU/mL)",
            min_value=10.0, max_value=900.0, value=80.0, step=1.0,
            help="Serum insulin level after 2 hours"
        )
        bmi = st.number_input(
            "6. Body Mass Index (BMI in kg/m²)",
            min_value=10.0, max_value=70.0, value=25.0, step=0.1,
            help="Body Mass Index (Normal: 18.5 - 24.9, Overweight: 25 - 29.9, Obese: ≥30)"
        )
        diabetes_pedigree = st.number_input(
            "7. Diabetes Pedigree Function",
            min_value=0.05, max_value=3.0, value=0.47, step=0.01,
            help="Genetic score reflecting diabetes family history"
        )
        age_diab = st.number_input(
            "8. Patient Age (Years)",
            min_value=1, max_value=120, value=30, step=1,
            help="Age of patient in years"
        )

    st.write("")
    predict_diab_btn = st.button("🔍 Predict Diabetes Risk", type="primary", use_container_width=True, key="btn_diab")

    if predict_diab_btn:
        feature_names = diabetes_features if diabetes_features else [
            "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
        ]

        patient_diab_df = pd.DataFrame([[
            pregnancies,
            glucose,
            blood_pressure,
            skin_thickness,
            insulin,
            bmi,
            diabetes_pedigree,
            age_diab
        ]], columns=feature_names)

        patient_diab_scaled = diabetes_scaler.transform(patient_diab_df)
        prob_diab = float(diabetes_model.predict(patient_diab_scaled, verbose=0)[0][0])
        risk_diab_percent = prob_diab * 100

        st.divider()
        st.subheader("Diabetes Prediction Result")

        res_d1, res_d2 = st.columns([1, 1.2])

        with res_d1:
            st.metric(
                label="Estimated Diabetes Risk",
                value=f"{risk_diab_percent:.1f}%"
            )
            st.progress(float(prob_diab))

            if prob_diab >= 0.5:
                st.error("⚠️ **High Risk of Diabetes**")
                st.write("The neural network predicts an elevated probability of diabetes based on the provided clinical markers.")
            else:
                st.success("✅ **Low Risk of Diabetes**")
                st.write("The neural network predicts a low likelihood of diabetes based on the provided clinical markers.")

        with res_d2:
            st.markdown("#### Health Biomarker Summary")
            alerts = []
            if glucose >= 126:
                alerts.append("• 🔴 **Glucose:** Elevated (≥ 126 mg/dL — Diabetic threshold)")
            elif glucose >= 100:
                alerts.append("• 🟡 **Glucose:** Impaired (100–125 mg/dL — Prediabetic range)")
            else:
                alerts.append("• 🟢 **Glucose:** Normal (< 100 mg/dL)")

            if bmi >= 30:
                alerts.append("• 🔴 **BMI:** Obese (≥ 30 kg/m² — Higher metabolic load)")
            elif bmi >= 25:
                alerts.append("• 🟡 **BMI:** Overweight (25–29.9 kg/m²)")
            else:
                alerts.append("• 🟢 **BMI:** Normal (18.5–24.9 kg/m²)")

            if blood_pressure >= 85:
                alerts.append("• 🟡 **Blood Pressure:** Elevated diastolic BP (≥ 85 mm Hg)")
            else:
                alerts.append("• 🟢 **Blood Pressure:** Normal diastolic BP (< 80 mm Hg)")

            for alert in alerts:
                st.markdown(alert)

            st.caption(
                "Model: Regularized Deep Neural Network (ReLU + Dropout 30% + L2 Regularization)."
            )

# ------------------------------------------------------------------------------
# TAB 2: HEART DISEASE RISK PREDICTION
# ------------------------------------------------------------------------------
with tab_heart:
    st.markdown("### Patient Health Indicators for Heart Disease")
    st.caption("Provide cardiovascular and clinical indicators below to estimate heart disease risk.")

    col_h1, col_h2, col_h3 = st.columns(3)

    with col_h1:
        age_heart = st.number_input(
            "1. Patient Age (Years)",
            min_value=18, max_value=120, value=54, step=1,
            key="h_age"
        )
        sex_heart = st.selectbox(
            "2. Biological Sex",
            options=["Male", "Female"],
            index=0,
            key="h_sex"
        )
        cp_map = {
            "0: Typical Angina": 0,
            "1: Atypical Angina": 1,
            "2: Non-anginal Pain": 2,
            "3: Asymptomatic": 3
        }
        cp_heart = st.selectbox(
            "3. Chest Pain Type (CP)",
            options=list(cp_map.keys()),
            index=1,
            key="h_cp",
            help="Type of chest discomfort experienced"
        )
        trestbps_heart = st.number_input(
            "4. Resting Blood Pressure (mm Hg)",
            min_value=70, max_value=250, value=130, step=1,
            key="h_trestbps",
            help="Resting blood pressure measured upon admission"
        )

    with col_h2:
        chol_heart = st.number_input(
            "5. Serum Cholesterol (mg/dL)",
            min_value=100, max_value=600, value=240, step=1,
            key="h_chol",
            help="Total serum cholesterol level (Desirable: < 200 mg/dL)"
        )
        fbs_heart = st.selectbox(
            "6. Fasting Blood Sugar > 120 mg/dL",
            options=["No (≤ 120 mg/dL)", "Yes (> 120 mg/dL)"],
            index=0,
            key="h_fbs"
        )
        restecg_map = {
            "0: Normal": 0,
            "1: ST-T Wave Abnormality": 1,
            "2: Left Ventricular Hypertrophy": 2
        }
        restecg_heart = st.selectbox(
            "7. Resting ECG Results",
            options=list(restecg_map.keys()),
            index=0,
            key="h_restecg"
        )
        thalach_heart = st.number_input(
            "8. Max Heart Rate Achieved (bpm)",
            min_value=50, max_value=230, value=150, step=1,
            key="h_thalach",
            help="Maximum heart rate attained during stress test"
        )

    with col_h3:
        exang_heart = st.selectbox(
            "9. Exercise Induced Angina",
            options=["No", "Yes"],
            index=0,
            key="h_exang"
        )
        oldpeak_heart = st.number_input(
            "10. ST Depression (Oldpeak)",
            min_value=0.0, max_value=7.0, value=1.0, step=0.1,
            key="h_oldpeak",
            help="ST depression induced by exercise relative to rest"
        )
        slope_map = {
            "0: Upsloping": 0,
            "1: Flat": 1,
            "2: Downsloping": 2
        }
        slope_heart = st.selectbox(
            "11. Slope of Peak Exercise ST",
            options=list(slope_map.keys()),
            index=1,
            key="h_slope"
        )
        ca_heart = st.selectbox(
            "12. Number of Major Vessels (0-3)",
            options=[0, 1, 2, 3],
            index=0,
            key="h_ca",
            help="Major vessels (0-3) colored by fluoroscopy"
        )
        thal_map = {
            "1: Normal": 1,
            "2: Fixed Defect": 2,
            "3: Reversible Defect": 3
        }
        thal_heart = st.selectbox(
            "13. Thalassemia Condition",
            options=list(thal_map.keys()),
            index=1,
            key="h_thal"
        )

    st.write("")
    predict_heart_btn = st.button("🔍 Predict Heart Disease Risk", type="primary", use_container_width=True, key="btn_heart")

    if predict_heart_btn:
        sex_val = 1 if sex_heart == "Male" else 0
        cp_val = cp_map[cp_heart]
        fbs_val = 1 if "Yes" in fbs_heart else 0
        restecg_val = restecg_map[restecg_heart]
        exang_val = 1 if exang_heart == "Yes" else 0
        slope_val = slope_map[slope_heart]
        thal_val = thal_map[thal_heart]

        heart_columns = heart_features if heart_features else [
            "age", "sex", "cp", "trestbps", "chol", "fbs",
            "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"
        ]

        patient_heart_df = pd.DataFrame([[
            age_heart,
            sex_val,
            cp_val,
            trestbps_heart,
            chol_heart,
            fbs_val,
            restecg_val,
            thalach_heart,
            exang_val,
            oldpeak_heart,
            slope_val,
            ca_heart,
            thal_val
        ]], columns=heart_columns)

        patient_heart_scaled = heart_scaler.transform(patient_heart_df)
        prob_heart = float(heart_model.predict(patient_heart_scaled, verbose=0)[0][0])
        risk_heart_percent = prob_heart * 100

        st.divider()
        st.subheader("Heart Disease Prediction Result")

        res_h1, res_h2 = st.columns([1, 1.2])

        with res_h1:
            st.metric(
                label="Estimated Heart Disease Risk",
                value=f"{risk_heart_percent:.1f}%"
            )
            st.progress(float(prob_heart))

            if prob_heart >= 0.5:
                st.error("⚠️ **High Risk of Heart Disease**")
                st.write("The neural network predicts an elevated probability of cardiovascular disease based on clinical indicators.")
            else:
                st.success("✅ **Low Risk of Heart Disease**")
                st.write("The neural network predicts a low likelihood of cardiovascular disease based on clinical indicators.")

        with res_h2:
            st.markdown("#### Cardiovascular Indicator Summary")
            h_alerts = []
            if trestbps_heart >= 140:
                h_alerts.append("• 🔴 **Blood Pressure:** Stage 2 Hypertension (≥ 140 mm Hg)")
            elif trestbps_heart >= 130:
                h_alerts.append("• 🟡 **Blood Pressure:** Stage 1 Hypertension (130–139 mm Hg)")
            else:
                h_alerts.append("• 🟢 **Blood Pressure:** Normal (< 130 mm Hg)")

            if chol_heart >= 240:
                h_alerts.append("• 🔴 **Cholesterol:** High (≥ 240 mg/dL)")
            elif chol_heart >= 200:
                h_alerts.append("• 🟡 **Cholesterol:** Borderline High (200–239 mg/dL)")
            else:
                h_alerts.append("• 🟢 **Cholesterol:** Desirable (< 200 mg/dL)")

            if exang_heart == "Yes":
                h_alerts.append("• 🔴 **Angina:** Exercise-induced chest pain reported")
            else:
                h_alerts.append("• 🟢 **Angina:** No exercise-induced chest pain")

            if oldpeak_heart >= 2.0:
                h_alerts.append("• 🟡 **ST Depression:** Significant exercise ST depression (≥ 2.0)")

            for alert in h_alerts:
                st.markdown(alert)

            st.caption(
                "Model: Regularized Deep Neural Network (ReLU + Dropout 30% + L2 Regularization)."
            )
