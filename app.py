import streamlit as st
import numpy as np
import pickle

# -----------------------------
# LOAD TRAINED OBJECTS
# -----------------------------
model = pickle.load(open('model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))
encoder = pickle.load(open('encoder.pkl', 'rb'))

# -----------------------------
# APP TITLE
# -----------------------------
st.set_page_config(page_title="Churn Prediction App")
st.title("📊 Bank Customer Churn Prediction")
st.write("Enter customer details to predict churn probability")

# -----------------------------
# USER INPUTS
# -----------------------------
credit_score = st.number_input("Credit Score", 300, 900, 600)
geography = st.selectbox("Geography", ["France", "Spain", "Germany"])
gender = st.selectbox("Gender", ["Male", "Female"])
age = st.slider("Age", 18, 100, 35)
tenure = st.slider("Tenure", 0, 10, 5)
balance = st.number_input("Balance", value=50000.0)
num_products = st.slider("Number of Products", 1, 4, 2)
has_cr_card = st.selectbox("Has Credit Card", [0, 1])
is_active_member = st.selectbox("Is Active Member", [0, 1])
estimated_salary = st.number_input("Estimated Salary", value=50000.0)

# -----------------------------
# PREPROCESS FUNCTION
# -----------------------------
def preprocess_input():
    gender_encoded = 1 if gender == "Male" else 0

    # Raw input (ORDER MUST MATCH TRAINING)
    input_data = np.array([[credit_score, geography, gender_encoded, age,
                            tenure, balance, num_products,
                            has_cr_card, is_active_member, estimated_salary]])

    # Apply encoder
    input_encoded = encoder.transform(input_data)

    # Apply scaling (same indices used during training)
    num_cols = [3, 5, 6, 7, 8, 11]
    input_encoded[:, num_cols] = scaler.transform(input_encoded[:, num_cols])

    return input_encoded

# -----------------------------
# PREDICTION
# -----------------------------
if st.button("Predict"):
    processed_input = preprocess_input()

    prediction = model.predict(processed_input)[0]
    probability = model.predict_proba(processed_input)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error(f"⚠️ Customer likely to churn (Probability: {probability:.2f})")
    else:
        st.success(f"✅ Customer not likely to churn (Probability: {probability:.2f})")