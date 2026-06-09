import streamlit as st
import pandas as pd

from src.classification_utils import (
    load_data,
    train_model
)

st.set_page_config(
    page_title="Titanic Survival Prediction",
    layout="wide"
)

st.title("🚢 Titanic Survival Prediction using Stacking Classifier")

st.write(
    "Enter passenger details and predict survival."
)

df = load_data()

@st.cache_resource
def get_model():
    return train_model()

model = get_model()

st.subheader("Passenger Information")

col1, col2 = st.columns(2)

with col1:

    pclass = st.selectbox(
        "Passenger Class",
        [1, 2, 3]
    )

    sex = st.selectbox(
        "Gender",
        ["male", "female"]
    )

    age = st.number_input(
        "Age",
        min_value=1,
        max_value=100,
        value=30
    )

with col2:

    sibsp = st.number_input(
        "Siblings/Spouses Aboard",
        min_value=0,
        max_value=10,
        value=0
    )

    parch = st.number_input(
        "Parents/Children Aboard",
        min_value=0,
        max_value=10,
        value=0
    )

    fare = st.number_input(
        "Fare",
        min_value=0.0,
        value=50.0
    )

    embarked = st.selectbox(
        "Embarked Port",
        ["C", "Q", "S"]
    )

if st.button("Predict Survival"):

    input_df = pd.DataFrame({

        "pclass": [pclass],
        "sex": [sex],
        "age": [age],
        "sibsp": [sibsp],
        "parch": [parch],
        "fare": [fare],
        "embarked": [embarked]
    })

    prediction = model.predict(
        input_df
    )[0]

    probability = model.predict_proba(
        input_df
    )[0]

    if prediction == 1:

        st.success(
            f"Passenger Survived ✅\n\nProbability: {probability[1]*100:.2f}%"
        )

    else:

        st.error(
            f"Passenger Did Not Survive ❌\n\nProbability: {probability[0]*100:.2f}%"
        )

st.markdown("---")

st.subheader("Dataset Preview")

st.dataframe(
    df.head()
)