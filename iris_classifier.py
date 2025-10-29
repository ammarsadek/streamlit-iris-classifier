import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import numpy as np

# Page Configuration
st.set_page_config(page_title="Iris Classifier", layout="wide")
st.title("🌸 Iris Flower Classifier")
st.write("Predict the species of an Iris flower based on its measurements")

# Load dataset
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = iris.target
species_map = dict(enumerate(iris.target_names))

# Sidebar Settings
st.sidebar.header("⚙️ Settings & Model Configuration")

# Model Selector
model_choice = st.sidebar.selectbox("Select Model", ["Random Forrest", "Logistic Regression"])

# Train button
if st.sidebar.button("🔁Train Model Again"):
    st.cache_data.clear()  # Clear cache for retraining
    st.success("✅ Model retrained successfully!")


# Train Model (cached for speed)
@st.cache_data
def train_model(model_type):
    if model_type == "Random Forrest":
        model = RandomForestClassifier(random_state=4)
    else:
        model = LogisticRegression(max_iter=200)
    model.fit(iris.data, iris.target)
    return model


model = train_model(model_choice)

# Sidebar user inputs
st.sidebar.header("🌼 Input Flower Measurements")
sepal_length = st.sidebar.slider("Sepal length", 4.0, 8.0, 5.8)
sepal_width = st.sidebar.slider("Sepal width", 2.0, 4.5, 3.0)
petal_length = st.sidebar.slider("Petal length", 1.0, 7.0, 4.0)
petal_width = st.sidebar.slider("Petal width", 0.1, 2.5, 1.2)

# Prediction
input_data = [[sepal_length, sepal_width, petal_length, petal_width]]
prediction = model.predict(input_data)
predicted_species = iris.target_names[prediction][0]

# Main Content
st.subheader("🌸 Prediction Result")
st.write(f"**Predicted Species:** {predicted_species.title()}")

# Display Species image
st.write("### 📷 Species Image")
images = {
    "setosa": "https://upload.wikimedia.org/wikipedia/commons/a/a7/Irissetosa1.jpg",
    "versicolor": "https://upload.wikimedia.org/wikipedia/commons/4/41/Iris_versicolor_3.jpg",
    "virginica": "https://upload.wikimedia.org/wikipedia/commons/9/9f/Iris_virginica.jpg"
}

st.image(images[predicted_species], caption=f"Iris {predicted_species.title()}", use_container_width=True)

# Probability Visualization
st.write("### 📊 Prediction Probabilities")
proba = model.predict_proba(input_data)
proba_df = pd.DataFrame(proba, columns=iris.target_names)
st.bar_chart(proba_df.T)

# Dataset Statistics
st.write("### 📈 Dataset Statistics")
st.dataframe(df.describe())

# Correlation Heatmap
st.write("### 🔥 Correlation Heatmap")
fig, ax = plt.subplots(figsize=(6, 4))
sns.heatmap(df.iloc[:, :-1].corr(), annot=True, cmap="coolwarm", ax=ax)
st.pyplot(fig)
