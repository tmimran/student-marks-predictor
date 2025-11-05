import streamlit as st
import pickle
import numpy as np
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="Marks Predictor", page_icon="")

st.title(" Student Marks Predictor")
st.write("Enter the number of hours studied (1-10) and **Click Predict** to see the predicted marks.")

def load_model(path: str="model.pkl"):
    """Load a machine learning model from a file."""
    import pickle

    with open(path, "rb") as f:
        model = pickle.load(f)
    return model

# Load the model
try:
    model = load_model("model.pkl")
except FileNotFoundError:
    st.error("Model file not found. Please ensure 'model.pkl' is in the working directory.")
    st.stop()

# Input: integer / float hours from 1 to 10

hours = st.number_input(
    label = "Hours Studied", 
    min_value=1.0, 
    max_value=10.0, 
    value=1.0, 
    step=0.1,
    format="%.1f") 

# Predict Button

if st.button("Predict"):
    try:
        X = np.array([[hours]], dtype=float)
        prediction = model.predict(X)
        predicted_marks = prediction[0]

        # show result
        st.success(f"Predicted Marks: {predicted_marks:.2f}")
        st.write("**Note:** This is a simple linear regression model and may not be highly accurate.")
    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")