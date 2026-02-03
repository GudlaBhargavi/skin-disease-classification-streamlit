import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
from class_names import class_names

st.set_page_config(
    page_title="Skin Disease Classification",
    page_icon="🩺",
    layout="centered"
)

st.title("🩺 Skin Disease Classification")
st.write("Upload a skin image to predict the disease using Deep Learning")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("DenseNet121_best_model.keras")

model = load_model()

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    img = image.resize((224, 224))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    if st.button("Predict"):
        prediction = model.predict(img)
        result = class_names[np.argmax(prediction)]

        st.success(f"🧠 Predicted Skin Disease: **{result}**")
