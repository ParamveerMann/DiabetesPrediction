import streamlit as st
from src.pred import predict_diabetes

st.title("Diabetes Prediction System")

inputs = []
labels = [
    ("Pregnancies",                 0,    20,    0,    1),
    ("Glucose",                     0,    300,   0,    1),
    ("Blood Pressure (mm Hg)",      0,    180,   0,    1),
    ("Skin Thickness (mm)",         0,    100,   0,    1),
    ("Insulin (µU/mL)",             0,    900,   0,    1),
    ("BMI",                         0.0,  70.0,  0.0,  0.1),
    ("Diabetes Pedigree Function",  0.0,  3.0,   0.0,  0.01),
    ("Age",                         1,    120,   1,    1),
]
 
with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    for i, (label, mn, mx, default, step) in enumerate(labels):     
        col = col1 if i % 2 == 0 else col2
        val = col.number_input(label, min_value=mn, max_value=mx, value=default, step=step)
        inputs.append(val)

    submitted = st.form_submit_button("🔍 Predict")

if submitted:
    with st.spinner("Analyzing..."):
        res = predict_diabetes(inputs)

    if res == 1:
        st.error("⚠️ Result: **Diabetic**")
    else:
        st.success("✅ Result: **Not Diabetic**")

# st.title("Test")
# st.write("App is working!")