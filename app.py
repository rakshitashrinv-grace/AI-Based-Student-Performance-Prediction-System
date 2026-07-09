import streamlit as st
import pickle
import numpy as np
import pandas as pd
from datetime import datetime

# --- Page Config ---
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide"
)

# --- Load Model ---
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# --- Theme Toggle ---
if "theme" not in st.session_state:
    st.session_state.theme = "Dark"

with st.sidebar:
    st.title("⚙️ Settings")
    theme = st.radio("Theme", ["Dark", "Light"], index=0 if st.session_state.theme == "Dark" else 1)
    st.session_state.theme = theme
    st.markdown("---")
    st.caption("AI-Based Student Performance Prediction System")
    st.caption("Built with Random Forest Classifier")

# --- Custom CSS based on theme ---
if theme == "Dark":
    bg_color = "#0e1117"
    card_color = "#1c1f26"
    text_color = "#fafafa"
    accent = "#4da6ff"
else:
    bg_color = "#f5f7fa"
    card_color = "#ffffff"
    text_color = "#1a1a1a"
    accent = "#0066cc"

st.markdown(f"""
    <style>
    .stApp {{
        background-color: {bg_color};
        color: {text_color};
    }}
    .metric-card {{
        background-color: {card_color};
        padding: 20px;
        border-radius: 10px;
        border: 1px solid {accent}33;
        text-align: center;
    }}
    h1, h2, h3 {{
        color: {accent};
    }}
    </style>
""", unsafe_allow_html=True)

# --- Header ---
st.title("🎓 AI-Based Student Performance Prediction System")
st.markdown("##### Faculty Input Form — Student Academic Record & Prediction")
st.markdown("---")

# --- Student Details Section ---
st.markdown("## 🪪 Student Details")
d1, d2, d3 = st.columns(3)

with d1:
    student_name = st.text_input("Student Name")
    register_number = st.text_input("Register Number")

with d2:
    roll_number = st.text_input("Roll Number")
    academic_year = st.selectbox("Academic Year", ["1st Year", "2nd Year", "3rd Year", "4th Year"])

with d3:
    degree = st.selectbox("Degree", ["B.E", "B.Tech", "B.Sc", "M.E", "M.Tech", "M.Sc", "Other"])
    course = st.text_input("Course / Branch (e.g. AI & Data Science)")

st.markdown("---")

# --- Academic Data Section ---
st.markdown("## 📊 Academic Performance Data")
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**📋 Attendance & Engagement**")
    attendance = st.number_input("Attendance (%)", min_value=0.0, max_value=100.0, value=85.0, step=0.1)
    participation_score = st.number_input("Participation Score (0-10)", min_value=0.0, max_value=10.0, value=7.0, step=0.1)

with col2:
    st.markdown("**📚 Academic Record**")
    previous_gpa = st.number_input("Previous GPA (0-5)", min_value=0.0, max_value=5.0, value=3.5, step=0.01)
    internal_test_average = st.number_input("Internal Test Average (%)", min_value=0.0, max_value=100.0, value=70.0, step=0.1)

with col3:
    st.markdown("**📝 Work & Study Habits**")
    assignment_submission_rate = st.number_input("Assignment Submission Rate (%)", min_value=0.0, max_value=100.0, value=80.0, step=0.1)
    study_hours_per_week = st.number_input("Study Hours per Week", min_value=0.0, max_value=80.0, value=10.0, step=0.5)

st.markdown("---")

# --- Predict Button ---
if st.button("🔍 Predict Performance", use_container_width=True):

    if not student_name or not register_number:
        st.warning("⚠️ Please enter at least Student Name and Register Number before predicting.")
    else:
        input_data = pd.DataFrame([[
            attendance,
            previous_gpa,
            assignment_submission_rate,
            study_hours_per_week,
            internal_test_average,
            participation_score
        ]], columns=[
            "attendance", "previous_gpa", "assignment_submission_rate",
            "study_hours_per_week", "internal_test_average", "participation_score"
        ])

        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]
        confidence = probabilities.max() * 100

        st.markdown("## 📄 Prediction Report")

        st.markdown(f"""
        <div class="metric-card" style="text-align:left;">
            <b>Name:</b> {student_name} &nbsp;&nbsp;|&nbsp;&nbsp;
            <b>Reg No:</b> {register_number} &nbsp;&nbsp;|&nbsp;&nbsp;
            <b>Roll No:</b> {roll_number}<br>
            <b>Degree:</b> {degree} &nbsp;&nbsp;|&nbsp;&nbsp;
            <b>Course:</b> {course} &nbsp;&nbsp;|&nbsp;&nbsp;
            <b>Year:</b> {academic_year}<br>
            <b>Report Generated:</b> {datetime.now().strftime("%d-%m-%Y %H:%M")}
        </div>
        """, unsafe_allow_html=True)

        st.markdown("")

        result_colors = {
            "Excellent": "🟢",
            "Good": "🔵",
            "Average": "🟡",
            "Needs Support": "🔴"
        }

        rcol1, rcol2 = st.columns(2)
        with rcol1:
            st.markdown(f"""
            <div class="metric-card">
                <h2>{result_colors.get(prediction, '⚪')} {prediction}</h2>
                <p>Predicted Performance Category</p>
            </div>
            """, unsafe_allow_html=True)

        with rcol2:
            st.markdown(f"""
            <div class="metric-card">
                <h2>{confidence:.1f}%</h2>
                <p>Model Confidence</p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("### Probability Breakdown")
        prob_df = pd.DataFrame({
            "Category": model.classes_,
            "Probability (%)": (probabilities * 100).round(2)
        }).sort_values("Probability (%)", ascending=False)
        st.bar_chart(prob_df.set_index("Category"))