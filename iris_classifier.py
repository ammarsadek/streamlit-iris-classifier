import streamlit as st
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

st.title("🌸 Iris Flower Classifier")
st.write("Predict the species of an Iris flower based on its measurements")

# Load dataset
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = iris.target
species_map = dict(enumerate(iris.target_names))

st.write('### Dataset Preview')
st.dataframe(df.head())

# Train model
model = RandomForestClassifier()
model.fit(iris.data, iris.target)

# Create interactive user inputs
st.sidebar.header("🔧 Input Flower Measurements")
sepal_length = st.sidebar.slider("Sepal length (cm)", 4.0, 8.0, 5.8)
sepal_width = st.sidebar.slider("Sepal width (cm)", 2.0, 4.5, 3.0)
petal_length = st.sidebar.slider("Petal length (cm)", 1.0, 7.0, 4.0)
petal_width = st.sidebar.slider("Petal width (cm)", 0.1, 2.5, 1.2)

# Prepare input for prediction
input_data = [[sepal_length, sepal_width, petal_length, petal_width]]
prediction = model.predict(input_data)[0]
predicted_species = iris.target_names[prediction]

st.subheader("🌼 Prediction Result")
st.write(f"The predicted Iris species is: **{predicted_species.title()}**")
