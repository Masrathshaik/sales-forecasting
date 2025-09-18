# app.py
import streamlit as st
import joblib
import os

st.set_page_config(page_title="Sales Forecasting", layout="centered")
st.title("📊 Sales Forecasting App")
st.write("Predict sales given month, day-of-week and year.")

if not os.path.exists("sales_forecast_lr.pkl"):
    st.error("Model file not found. Run `python train_model.py` first.")
else:
    model = joblib.load("sales_forecast_lr.pkl")

    month = st.number_input("Month (1-12):", 1, 12, 1)
    day_of_week = st.number_input("Day of Week (0=Mon, 6=Sun):", 0, 6, 0)
    year = st.number_input("Year:", 2020, 2030, 2023)

    if st.button("Predict"):
        pred = model.predict([[month, day_of_week, year]])[0]
        st.success(f"Predicted Sales: {pred:.2f}")