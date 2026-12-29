"""Streamlit app that predicts whether a bank customer will leave the bank.

Run with: streamlit run app.py
"""

import pickle

import pandas as pd
import streamlit as st
from tensorflow.keras.models import load_model


# ---------- Load the saved files ----------
@st.cache_resource  # load once, not on every widget change
def load_artifacts():
    # compile=False: we only predict, so no optimizer or loss is needed
    model = load_model("model.h5", compile=False)

    # The same encoders and scaler that were fitted during training
    with open("label_encoder_gender.pkl", "rb") as file:
        label_encoder_gender = pickle.load(file)
    with open("onehot_encoder_geo.pkl", "rb") as file:
        geo_encoder = pickle.load(file)
    with open("scaler.pkl", "rb") as file:
        scaler = pickle.load(file)
    return model, label_encoder_gender, geo_encoder, scaler


model, label_encoder_gender, geo_encoder, scaler = load_artifacts()

# ---------- User inputs ----------
st.title("Bank customer churn prediction")

# Two columns to keep the page compact
left, right = st.columns(2)
with left:
    # Dropdown options come from the encoders, so they match the training data
    geography = st.selectbox("Geography", geo_encoder.categories_[0])
    gender = st.selectbox("Gender", label_encoder_gender.classes_)
    # slider arguments: label, minimum, maximum, default
    age = st.slider("Age", 18, 92, 40)
    tenure = st.slider("Tenure (years)", 0, 10, 3)
    num_products = st.slider("Number of products", 1, 4, 1)
with right:
    credit_score = st.number_input("Credit score", 300, 900, 600)
    balance = st.number_input("Balance", min_value=0.0, value=60000.0, step=1000.0)
    salary = st.number_input("Estimated salary", min_value=0.0, value=50000.0, step=1000.0)
    has_card = st.selectbox("Has a credit card?", ["Yes", "No"])
    is_active = st.selectbox("Active member?", ["Yes", "No"])

# ---------- Prediction ----------
# The block below runs only when the button is clicked
if st.button("Predict churn"):
    # One-row table with the same columns as the training data
    customer = pd.DataFrame([{
        "CreditScore": credit_score,
        "Geography": geography,
        "Gender": gender,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": num_products,
        # Convert Yes/No into 1/0
        "HasCrCard": int(has_card == "Yes"),
        "IsActiveMember": int(is_active == "Yes"),
        "EstimatedSalary": salary,
    }])

    # Encode Gender into 0/1
    customer["Gender"] = label_encoder_gender.transform(customer["Gender"])

    # One-hot encode Geography into three 0/1 columns
    geo_df = pd.DataFrame(
        geo_encoder.transform(customer[["Geography"]]),
        columns=geo_encoder.get_feature_names_out(["Geography"]),
    )
    # Replace the text column with the encoded columns
    customer = pd.concat([customer.drop(columns=["Geography"]), geo_df], axis=1)


    # Scale the values, then predict; [0][0] picks the single result
    probability = float(model.predict(scaler.transform(customer), verbose=0)[0][0])


    # ---------- Show the result ----------
    st.metric("Exit probability", f"{probability:.1%}")
    st.progress(probability)
    # 0.5 is the cut-off; lower it to flag more at-risk customers
    if probability >= 0.5:
        st.error("This customer is likely to leave.")
    else:
        st.success("This customer is likely to stay.")
