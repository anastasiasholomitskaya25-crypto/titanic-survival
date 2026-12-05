import streamlit as st
import pandas as pd
import joblib
model = joblib.load('titanic_model.pkl')
st.title("Titanic survival predictor")
st.write("Enter the passenger details below to see if our AI thinks they would have survived.")
pclass = st.selectbox("Passenger Class (1 - 1st, 2 = 2nd, 3 = 3rd)", [1, 2, 3])
age = st.slider("Age", 1, 80, 25)
fare = st.number_input("Fare paid ($)", 0.0, 500.0, 30.0)
sex = st.selectbox("Sex", ["Male", "Female"])
sibps = st.number_input("Number of siblings/Spouses aboard", 0, 8, 0)
parch = st.number_input("Number of parents/children aboard", 0, 6, 0)
sex_male = True if sex == "Male" else False
if st.button ("Predict Survival"):
    features = [[pclass, age, fare, sex_male, sibps, parch]]
    prediction = model.predict(features)
    if prediction[0] == 1:
        st.success("The AI predicts this passenger SURVIVED!")
    else:
        st.error("The AI predicts this passenger did NOt survive.")
