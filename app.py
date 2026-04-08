import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Heart Attack Prediction System", layout="wide", initial_sidebar_state="expanded")

st.sidebar.markdown("## 🎨 UI Theme Engine")
theme = st.sidebar.selectbox("Select Theme", ["Patriot Mode", "Valentine Mode", "Pitch Black", "Pure White"])

if theme == "Patriot Mode":
    css = """
    <style>
    .stApp {background-color: #0a192f;}
    h1, h2, h3, p, label, span {color: #ffffff !important;}
    .stButton>button {background-color: #d32f2f; color: white; padding: 20px; font-size: 24px; font-weight: bold; border-radius: 10px; width: 100%; border: 2px solid white; transition: 0.3s;}
    .stButton>button:hover {background-color: white; color: #d32f2f; border: 2px solid #d32f2f; transform: scale(1.02);}
    </style>
    """
elif theme == "Valentine Mode":
    css = """
    <style>
    .stApp {background-color: #ffebee;}
    h1, h2, h3, p, label, span {color: #880e4f !important;}
    .stButton>button {background-color: #c2185b; color: white; padding: 20px; font-size: 24px; font-weight: bold; border-radius: 10px; width: 100%; border: none; transition: 0.3s;}
    .stButton>button:hover {background-color: #f8bbd0; color: #c2185b; transform: scale(1.02);}
    </style>
    """
elif theme == "Pitch Black":
    css = """
    <style>
    .stApp {background-color: #000000;}
    h1, h2, h3, p, label, span {color: #ffffff !important;}
    .stButton>button {background-color: #333333; color: white; padding: 20px; font-size: 24px; font-weight: bold; border-radius: 10px; width: 100%; border: 1px solid white; transition: 0.3s;}
    .stButton>button:hover {background-color: #ffffff; color: #000000; transform: scale(1.02);}
    </style>
    """
else:
    css = """
    <style>
    .stApp {background-color: #ffffff;}
    h1, h2, h3, p, label, span {color: #000000 !important;}
    .stButton>button {background-color: #000000; color: white; padding: 20px; font-size: 24px; font-weight: bold; border-radius: 10px; width: 100%; border: none; transition: 0.3s;}
    .stButton>button:hover {background-color: #e0e0e0; color: #000000; transform: scale(1.02);}
    </style>
    """

st.markdown(css, unsafe_allow_html=True)

st.markdown("<h1 style='text-align: center; font-size: 50px;'>🫀 Heart Attack Risk Prediction System</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; font-size: 20px;'>Advanced Machine Learning Diagnostic Dashboard</p>", unsafe_allow_html=True)
st.markdown("---")

try:
    model = joblib.load('heart_model.pkl')
except:
    st.error("Error: 'heart_model.pkl' not found! Please ensure the model file is in the same directory.")
    st.stop()

col1, col2, col3, col4 = st.columns(4)

with col1:
    age = st.slider("Age", 20, 80, 50)
    sex_str = st.selectbox("Sex", ["Male", "Female"])
    cp = st.selectbox("Chest Pain Type (0-3)", [0, 1, 2, 3])
    sex = 1 if sex_str == "Male" else 0

with col2:
    trtbps = st.slider("Resting Blood Pressure", 90, 200, 120)
    chol = st.slider("Cholesterol", 100, 500, 200)
    fbs_str = st.selectbox("Fasting Blood Sugar > 120", ["True", "False"])
    fbs = 1 if fbs_str == "True" else 0

with col3:
    restecg = st.selectbox("Resting ECG (0-2)", [0, 1, 2])
    thalachh = st.slider("Max Heart Rate", 70, 210, 150)
    exng_str = st.selectbox("Exercise Induced Angina", ["Yes", "No"])
    exng = 1 if exng_str == "Yes" else 0

with col4:
    oldpeak = st.slider("ST Depression (oldpeak)", 0.0, 6.5, 1.0, 0.1)
    slp = st.selectbox("Slope (0-2)", [0, 1, 2])
    caa = st.selectbox("Major Vessels (0-4)", [0, 1, 2, 3, 4])
    thall = st.selectbox("Thal Rate (0-3)", [0, 1, 2, 3])

st.markdown("<br><br>", unsafe_allow_html=True)

if st.button("🔍 CHECK PATIENT RISK STATUS"):
    input_data = pd.DataFrame([[age, sex, cp, trtbps, chol, fbs, restecg, thalachh, exng, oldpeak, slp, caa, thall]], 
                              columns=['age', 'sex', 'cp', 'trtbps', 'chol', 'fbs', 'restecg', 'thalachh', 'exng', 'oldpeak', 'slp', 'caa', 'thall'])
    
    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]
    max_prob = max(probabilities) * 100
    
    st.markdown("---")
    
    if prediction == 0:
        st.markdown(f"""
        <div style="background-color: #ffebee; border: 3px solid #d32f2f; border-radius: 15px; padding: 30px; text-align: center;">
            <h1 style="color: #d32f2f !important; font-size: 50px;">⚠️ HIGH RISK ({max_prob:.1f}%)</h1>
            <h3 style="color: #d32f2f !important;">The model predicts a significant risk of a heart attack with {max_prob:.1f}% confidence. Immediate medical attention is recommended.</h3>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div style="background-color: #e8f5e9; border: 3px solid #2e7d32; border-radius: 15px; padding: 30px; text-align: center;">
            <h1 style="color: #2e7d32 !important; font-size: 50px;">✅ LOW RISK ({max_prob:.1f}%)</h1>
            <h3 style="color: #2e7d32 !important;">The model predicts a low risk of a heart attack with {max_prob:.1f}% confidence. Patient is in a safe range.</h3>
        </div>
        """, unsafe_allow_html=True)