import streamlit as st
import numpy as np
import joblib

# Load trained model
model = joblib.load("iris_random_forest_model.joblib")

# Page configuration
st.set_page_config(page_title="Iris Prediction App", layout="centered")

st.title("🌸 Iris Flower Prediction")
st.write("Enter Iris flower features to predict the species")

# User inputs
sepal_length = st.number_input("Sepal Length (cm)", min_value=0.0, step=0.1)
sepal_width  = st.number_input("Sepal Width (cm)", min_value=0.0, step=0.1)
petal_length = st.number_input("Petal Length (cm)", min_value=0.0, step=0.1)
petal_width  = st.number_input("Petal Width (cm)", min_value=0.0, step=0.1)

# Prediction
if st.button("Predict"):
    input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    prediction = model.predict(input_data)

    classes = ["Setosa", "Versicolor", "Virginica"]
    st.success(f"✅ Predicted Iris Species: **{classes[prediction[0]]}**")
