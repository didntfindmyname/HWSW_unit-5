"""
Heart Health Monitoring System — Streamlit Frontend
Beautiful, minimal UI that calls the FastAPI backend for predictions.
"""

import os
import requests
import streamlit as st

# ── Configuration ─────────────────────────────────────────────────────
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

# ── Page setup ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Heart Health Monitoring System",
    page_icon="❤️",
    layout="centered",
)

# ── Custom CSS for polished look ──────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .main-title {
        text-align: center;
        font-size: 2.4rem;
        font-weight: 700;
        background: linear-gradient(135deg, #e63946, #f77f00, #fcbf49);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }

    .subtitle {
        text-align: center;
        color: #888;
        font-size: 1rem;
        margin-bottom: 2rem;
    }

    .result-card {
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        margin-top: 1.5rem;
        box-shadow: 0 4px 24px rgba(0,0,0,0.12);
    }

    .healthy {
        background: linear-gradient(135deg, #d4edda, #c3e6cb);
        border: 2px solid #28a745;
    }

    .at-risk {
        background: linear-gradient(135deg, #f8d7da, #f5c6cb);
        border: 2px solid #dc3545;
    }

    .result-label {
        font-size: 1.8rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }

    .result-prob {
        font-size: 1.1rem;
        color: #555;
    }

    div.stButton > button {
        width: 100%;
        padding: 0.75rem;
        font-size: 1.1rem;
        font-weight: 600;
        border-radius: 12px;
        border: none;
        color: white;
        background: linear-gradient(135deg, #e63946, #d62839);
        cursor: pointer;
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }

    div.stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(230, 57, 70, 0.4);
    }

    .divider {
        border: none;
        border-top: 1px solid #eee;
        margin: 1.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">❤️ Heart Health Monitoring System</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Enter patient data below to assess heart disease risk</div>', unsafe_allow_html=True)
st.markdown('<hr class="divider">', unsafe_allow_html=True)

# ── Input form ────────────────────────────────────────────────────────
with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        age = st.slider("Age", 25, 80, 50)
        sex = st.selectbox("Sex", [0, 1], format_func=lambda x: "Female" if x == 0 else "Male")
        cp = st.selectbox("Chest Pain Type", [0, 1, 2, 3],
                          format_func=lambda x: ["Typical Angina", "Atypical Angina",
                                                  "Non-anginal Pain", "Asymptomatic"][x])
        trestbps = st.slider("Resting Blood Pressure (mm Hg)", 90, 200, 130)
        chol = st.slider("Cholesterol (mg/dl)", 120, 400, 250)

    with col2:
        fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1],
                           format_func=lambda x: "No" if x == 0 else "Yes")
        restecg = st.selectbox("Resting ECG", [0, 1, 2],
                               format_func=lambda x: ["Normal", "ST-T Abnormality", "LV Hypertrophy"][x])
        thalach = st.slider("Max Heart Rate", 70, 210, 150)
        exang = st.selectbox("Exercise-Induced Angina", [0, 1],
                             format_func=lambda x: "No" if x == 0 else "Yes")
        oldpeak = st.slider("ST Depression (oldpeak)", 0.0, 6.2, 1.0, step=0.1)

    submitted = st.form_submit_button("🔍  Predict Heart Disease Risk")

# ── Prediction ────────────────────────────────────────────────────────
if submitted:
    payload = {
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
    }

    with st.spinner("Analyzing patient data…"):
        try:
            response = requests.post(f"{BACKEND_URL}/predict", json=payload, timeout=10)
            response.raise_for_status()
            result = response.json()

            prediction = result["prediction"]
            probability = result["probability"]

            if prediction == 0:
                st.markdown(f"""
                <div class="result-card healthy">
                    <div class="result-label">✅ Healthy</div>
                    <div class="result-prob">Risk probability: <b>{probability:.2%}</b></div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-card at-risk">
                    <div class="result-label">⚠️ At Risk</div>
                    <div class="result-prob">Risk probability: <b>{probability:.2%}</b></div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown('<hr class="divider">', unsafe_allow_html=True)

            with st.expander("📊 Raw API Response"):
                st.json(result)

        except requests.exceptions.ConnectionError:
            st.error("❌ Cannot connect to the backend. Make sure the FastAPI server is running on " + BACKEND_URL)
        except requests.exceptions.Timeout:
            st.error("⏱️ Request timed out. The backend may be overloaded.")
        except Exception as e:
            st.error(f"❌ An error occurred: {e}")

# ── Footer ────────────────────────────────────────────────────────────
st.markdown('<hr class="divider">', unsafe_allow_html=True)
st.markdown(
    '<div style="text-align:center;color:#aaa;font-size:0.85rem;">'
    'Heart Health Monitoring System &bull; ML + DevOps Project &bull; 2026'
    '</div>',
    unsafe_allow_html=True,
)
