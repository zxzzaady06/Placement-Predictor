import streamlit as st
import joblib
import numpy as np

# Load saved model
model = joblib.load("placement_model.pkl")

st.title("🎓 Student Placement Predictor")

st.write("Enter student details below:")

cgpa = st.number_input("CGPA", 0.0, 10.0, 7.0)
skill_count = st.number_input("Skill Count", 0, 20, 5)
internships = st.number_input("Internships", 0, 10, 1)
projects = st.number_input("Projects", 0, 20, 3)
certifications = st.number_input("Certifications", 0, 20, 2)

if st.button("Predict"):

    input_data = np.array([[cgpa, skill_count, internships, projects, certifications]])

    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)

    if prediction[0] == 1:
        st.success("Likely to be Placed")
        st.write(f"Confidence: {probability[0][1]*100:.2f}%")
    else:
        st.error("Not Likely to be Placed")
        st.write(f"Confidence: {probability[0][0]*100:.2f}%")