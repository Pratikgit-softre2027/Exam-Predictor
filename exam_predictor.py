import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

# Page Configuration
st.set_page_config(page_title="Dynamic ML Exam Predictor", page_icon="🎯", layout="wide")

st.title("🎯 Student Exam Score Predictor (Dynamic Machine Learning)")
st.write("Upload any student dataset (CSV) to train the ML model live, or use the default dataset!")
st.sidebar.image("logo.png.jpeg", width=120)
# --- SIDEBAR: UPLOAD CUSTOM CSV DATASET ---
st.sidebar.header("📂 Dataset Options")

# Default dataset
default_data = {
    "Study_Hours": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "Sleep_Hours": [8, 8, 7, 7, 7, 6, 6, 6, 6, 5],
    "Previous_Score": [40, 48, 55, 60, 68, 74, 80, 86, 91, 96],
    "Final_Exam_Score": [42, 50, 58, 63, 70, 77, 83, 89, 94, 99]
}
default_df = pd.DataFrame(default_data)

# Allow judges/users to download a sample CSV to test uploading
csv_sample = default_df.to_csv(index=False).encode('utf-8')
st.sidebar.download_button(
    label="📥 Download Sample CSV",
    data=csv_sample,
    file_name="sample_student_data.csv",
    mime="text/csv"
)

# File Uploader for custom CSV
uploaded_file = st.sidebar.file_uploader("Upload Your Own CSV File:", type=["csv"])

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        required_cols = {"Study_Hours", "Sleep_Hours", "Previous_Score", "Final_Exam_Score"}
        if required_cols.issubset(df.columns):
            st.sidebar.success("✅ Custom CSV Loaded & Model Trained!")
        else:
            st.sidebar.error("CSV must have columns: Study_Hours, Sleep_Hours, Previous_Score, Final_Exam_Score")
            df = default_df
    except Exception as e:
        st.sidebar.error(f"Error reading file: {e}")
        df = default_df
else:
    df = default_df
    st.sidebar.info("ℹ️ Currently using default training data.")

# --- TRAIN THE ML MODEL LIVE ---
X = df[["Study_Hours", "Sleep_Hours", "Previous_Score"]]
y = df["Final_Exam_Score"]

model = LinearRegression()
model.fit(X, y)

# Calculate Model Accuracy (R² Score) for Judges
accuracy = model.score(X, y) * 100

# --- MAIN UI ---
col1, col2 = st.columns([1, 1.2])

with col1:
    st.subheader("📝 Enter Student Routine:")
    study = st.slider("Daily Study Hours:", min_value=0.0, max_value=14.0, value=5.0, step=0.5)
    sleep = st.slider("Daily Sleep Hours:", min_value=3.0, max_value=12.0, value=7.0, step=0.5)
    prev_score = st.number_input("Previous Exam Score (%):", min_value=0, max_value=100, value=70)
    
    if st.button("🔮 Predict Final Score"):
        input_data = pd.DataFrame([[study, sleep, prev_score]], columns=["Study_Hours", "Sleep_Hours", "Previous_Score"])
        prediction = model.predict(input_data)[0]
        final_pred = max(0.0, min(100.0, prediction))
        
        st.divider()
        m1, m2 = st.columns(2)
        m1.metric("🎯 Predicted Final Score", f"{final_pred:.1f} %")
        m2.metric("🧠 Model Accuracy (R²)", f"{accuracy:.1f} %")
        
        if final_pred >= 85:
            st.success("🌟 Excellent! Keep up this routine for top grades!")
        elif final_pred >= 60:
            st.info("👍 Good! Increasing study time by 1 hour can boost your score even more.")
        else:
            st.warning("⚠️ Needs Improvement! Try to dedicate more focused study hours.")

with col2:
    st.subheader("📊 Active Training Dataset & Trend")
    st.dataframe(df, use_container_width=True)
    st.line_chart(df.set_index("Study_Hours")["Final_Exam_Score"])