import streamlit as st
import joblib
import pandas as pd

# Load model
model = joblib.load("model.pkl")

# Page config
st.set_page_config(page_title="Student Predictor", layout="centered")

# Title
st.title("🎓 Student Performance Predictor")
st.markdown("Predict student marks using AI/ML")

# Sidebar
st.sidebar.header("Input Parameters")

hours = st.sidebar.slider("📚 Study Hours", 0, 10, 5)
sleep = st.sidebar.slider("😴 Sleep Hours", 0, 10, 7)
attendance = st.sidebar.slider("📊 Attendance (%)", 0, 100, 75)

# Convert to dataframe
input_data = pd.DataFrame(
    [[hours, sleep, attendance]],
    columns=['Hours_Studied', 'Sleep_Hours', 'Attendance']
)

# Prediction button
if st.button("Predict Marks"):
    result = model.predict(input_data)[0]

    st.subheader("📈 Prediction Result")
    st.success(f"Predicted Marks: {result:.2f}")

    # Performance level
    if result >= 80:
        st.info("Excellent Performance 🔥")
    elif result >= 60:
        st.info("Good Performance 👍")
    else:
        st.warning("Needs Improvement ⚠️")

# Show input data
st.subheader("📋 Input Data")
st.write(input_data)