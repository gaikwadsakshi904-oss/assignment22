import streamlit as st
import pandas as pd
import joblib


# ---------------- Page Configuration ----------------

st.set_page_config(
    page_title="HeartCare AI",
    page_icon="❤️",
    layout="wide"
)


# ---------------- Load Model ----------------

model = joblib.load("models/heart_model.pkl")
columns = joblib.load("models/columns.pkl")


# ---------------- Custom CSS ----------------

st.markdown(
    """
    <style>

    .main-title {
        text-align:center;
        font-size:45px;
        font-weight:bold;
        color:#d63031;
    }

    .sub-title {
        text-align:center;
        font-size:20px;
        color:#555;
    }

    .card {
        padding:20px;
        border-radius:15px;
        background-color:#f8f9fa;
        box-shadow:0px 0px 10px #cccccc;
        margin-bottom:20px;
    }

    .result {
        padding:20px;
        border-radius:15px;
        text-align:center;
        font-size:25px;
        font-weight:bold;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ---------------- Header ----------------

st.markdown(
    "<div class='main-title'>❤️ HeartCare AI</div>",
    unsafe_allow_html=True
)

st.markdown(
    "<div class='sub-title'>Smart Machine Learning System for Heart Disease Prediction</div>",
    unsafe_allow_html=True
)

st.write("")

st.info(
    "This application uses Machine Learning to analyze patient health details "
    "and predict the possibility of heart disease."
)


# ---------------- Input Section ----------------


st.markdown(
    "<div class='card'>",
    unsafe_allow_html=True
)

st.subheader("👤 Patient Information")


col1, col2, col3 = st.columns(3)


with col1:

    age = st.number_input(
        "Age",
        1,
        120,
        40
    )

    sex = st.selectbox(
        "Gender",
        ["Male","Female"]
    )

    chestpain = st.selectbox(
        "Chest Pain Type",
        ["ATA","NAP","ASY","TA"]
    )


with col2:

    restingbp = st.number_input(
        "Resting Blood Pressure",
        80,
        250,
        120
    )

    cholesterol = st.number_input(
        "Cholesterol Level",
        0,
        700,
        200
    )

    fastingbs = st.selectbox(
        "Fasting Blood Sugar",
        [0,1]
    )


with col3:

    restingecg = st.selectbox(
        "Resting ECG",
        ["Normal","ST","LVH"]
    )

    maxhr = st.number_input(
        "Maximum Heart Rate",
        60,
        220,
        150
    )

    exerciseangina = st.selectbox(
        "Exercise Angina",
        ["No","Yes"]
    )


oldpeak = st.slider(
    "Oldpeak Value",
    0.0,
    10.0,
    1.0
)


stslope = st.selectbox(
    "ST Slope",
    ["Up","Flat","Down"]
)


st.markdown(
    "</div>",
    unsafe_allow_html=True
)


# ---------------- Data Preparation ----------------


input_data = {

    "Age": age,
    "RestingBP": restingbp,
    "Cholesterol": cholesterol,
    "FastingBS": fastingbs,
    "MaxHR": maxhr,
    "Oldpeak": oldpeak,

    "Sex_M":1 if sex=="Male" else 0,

    "ChestPainType_ATA":1 if chestpain=="ATA" else 0,
    "ChestPainType_NAP":1 if chestpain=="NAP" else 0,
    "ChestPainType_TA":1 if chestpain=="TA" else 0,

    "RestingECG_Normal":1 if restingecg=="Normal" else 0,
    "RestingECG_ST":1 if restingecg=="ST" else 0,

    "ExerciseAngina_Y":1 if exerciseangina=="Yes" else 0,

    "ST_Slope_Flat":1 if stslope=="Flat" else 0,
    "ST_Slope_Up":1 if stslope=="Up" else 0

}


input_df = pd.DataFrame([input_data])


input_df = input_df.reindex(
    columns=columns,
    fill_value=0
)


# ---------------- Prediction ----------------


st.write("")


if st.button(
    "🔍 Analyze Heart Health",
    use_container_width=True
):

    prediction = model.predict(input_df)


    st.write("")


    if prediction[0]==1:

        st.markdown(
            """
            <div class='result'
            style='background-color:#ffcccc;color:#b30000'>
            ⚠️ High Risk of Heart Disease
            </div>
            """,
            unsafe_allow_html=True
        )

        st.warning(
            "Please consult a healthcare professional for proper medical advice."
        )


    else:

        st.markdown(
            """
            <div class='result'
            style='background-color:#ccffcc;color:#006600'>
            ✅ Low Risk - No Heart Disease Detected
            </div>
            """,
            unsafe_allow_html=True
        )

        st.success(
            "Maintain a healthy lifestyle with regular exercise and checkups."
        )


# ---------------- Extra Information ----------------


st.markdown("---")

st.subheader("📌 Health Tips")

tips = [
    "🥗 Maintain a balanced diet",
    "🏃 Exercise regularly",
    "🚭 Avoid smoking",
    "😴 Get proper sleep",
    "🩺 Regular health checkups"
]


for tip in tips:
    st.write(tip)


st.markdown("---")

st.caption(
    "Developed by Sakshi Jairam Gaikwad | AIML Project ❤️"
)