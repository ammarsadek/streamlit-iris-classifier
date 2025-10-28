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

