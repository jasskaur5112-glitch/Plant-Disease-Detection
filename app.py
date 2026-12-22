
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import os
import cv2

from PIL import Image
from tensorflow.keras.applications.resnet50 import preprocess_input

# Project paths
PROJECT_PATH = "/content/drive/MyDrive/Plant_Disease_Detection_Project"

MODEL_PATH = os.path.join(
    PROJECT_PATH, "Models", "resnet50_plant_disease.keras"
)

CLASS_PATH = os.path.join(
    PROJECT_PATH, "Models", "class_names.json"
)

# Load model and classes
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

with open(CLASS_PATH, "r") as f:
    class_names = json.load(f)


# Grad-CAM function
def generate_gradcam(img_array):

    base_model = model.get_layer("resnet50")

    x = base_model.output

    for layer in model.layers[1:]:
        x = layer(x)

    grad_model = tf.keras.Model(
        inputs=base_model.input,
        outputs=[
            base_model.get_layer("conv5_block3_out").output,
            x
        ]
    )

    with tf.GradientTape() as tape:

        conv_outputs, predictions = grad_model(
            img_array, training=False
        )

        pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)

    pooled_grads = tf.reduce_mean(
        grads, axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]

    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + tf.keras.backend.epsilon()
    )

    return heatmap.numpy()


# Recommendations
def get_recommendation(disease):

    if "healthy" in disease.lower():
        return "The plant appears healthy. Continue regular watering, proper sunlight and routine monitoring."

    return (
        "This prediction may indicate a plant disease. "
        "Remove severely affected leaves where appropriate, "
        "avoid overhead watering, maintain good air circulation "
        "and seek local agricultural expert advice for treatment."
    )


# Streamlit Interface
st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="wide"
)

st.title("🌿 Automated Plant Disease Detection")
st.subheader("Deep Learning Based Plant Disease Classification")

st.write(
    "Upload a plant leaf image to predict its possible disease "
    "using the ResNet50 deep learning model."
)

uploaded_file = st.file_uploader(
    "Upload Leaf Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Leaf Image", width=350)

    if st.button("Detect Disease"):

        resized_image = image.resize((224, 224))

        img_array = np.array(resized_image).astype("float32")

        img_array = np.expand_dims(img_array, axis=0)

        img_array = preprocess_input(img_array)

        predictions = model.predict(img_array)

        predicted_index = np.argmax(predictions[0])

        disease = class_names[predicted_index]

        confidence = float(predictions[0][predicted_index]) * 100

        st.success(f"Prediction: {disease}")

        st.metric("Prediction Confidence", f"{confidence:.2f}%")

        st.subheader("Disease Management Guidance")

        st.info(get_recommendation(disease))

        # Grad-CAM
        heatmap = generate_gradcam(img_array)

        heatmap = cv2.resize(
            heatmap,
            (image.size[0], image.size[1])
        )

        heatmap_colored = cv2.applyColorMap(
            np.uint8(255 * heatmap),
            cv2.COLORMAP_JET
        )

        heatmap_colored = cv2.cvtColor(
            heatmap_colored,
            cv2.COLOR_BGR2RGB
        )

        original = np.array(image)

        overlay = cv2.addWeighted(
            original, 0.6,
            heatmap_colored, 0.4,
            0
        )

        st.subheader("Grad-CAM Visualization")

        st.image(
            overlay,
            caption="Model Attention Visualization",
            width=450
        )

st.markdown("---")

st.caption(
    "Academic Project | Plant Disease Detection using Deep Learning | 15 Classes"
)
