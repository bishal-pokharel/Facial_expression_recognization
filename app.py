# app.py
import streamlit as st
import numpy as np
import cv2
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
import json

# -------------------------------
# CONFIG
# -------------------------------
MODEL_PATH = "emotion_mnv2.keras"
LABELS_JSON = "labels.json"
IMG_SIZE = 224

# -------------------------------
# Load Model & Labels
# -------------------------------
@st.cache_resource
def load_emotion_model():
    return load_model(MODEL_PATH)

@st.cache_data
def load_labels():
    with open(LABELS_JSON, "r") as f:
        labels = json.load(f)
    return {int(k): v for k, v in labels.items()}

model = load_emotion_model()
idx_to_label = load_labels()
labels = [idx_to_label[i] for i in range(len(idx_to_label))]

# -------------------------------
# Face Detection with Haar Cascade
# -------------------------------
def detect_faces(image_rgb):
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    return faces

# -------------------------------
# Preprocess & Predict Emotion
# -------------------------------
def predict_emotion(face_img):
    """Resize, preprocess, and predict emotion"""
    face_resized = cv2.resize(face_img, (IMG_SIZE, IMG_SIZE))
    face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)
    arr = np.expand_dims(face_rgb.astype("float32"), axis=0)
    arr = preprocess_input(arr)  # MobileNetV2 preprocessing
    pred = model.predict(arr, verbose=0)[0]
    return pred

# -------------------------------
# Process Image: Detect or Use Full Image as Face
# -------------------------------
def process_image(image_rgb):
    """Detect faces or fallback to full image if small (e.g., FER 48x48)"""
    faces = detect_faces(image_rgb)
    results = []

    if len(faces) == 0:
        h, w = image_rgb.shape[:2]
        # If image is small, assume it's already a cropped face
        if h >= 32 and w >= 32:
            st.info("No face detected — treating the entire image as a face (e.g., FER-style input).")
            results.append({
                "face_img": image_rgb,
                "label": "Single Face"
            })
        else:
            st.warning("Image is too small for prediction.")
            return []
    else:
        st.success(f"✅ Found {len(faces)} face(s).")
        for i, (x, y, w, h) in enumerate(faces):
            # Add padding around face
            pad = int(0.15 * w)
            x1 = max(x - pad, 0)
            y1 = max(y - pad, 0)
            x2 = min(x + w + pad, image_rgb.shape[1])
            y2 = min(y + h + pad, image_rgb.shape[0])
            face_cropped = image_rgb[y1:y2, x1:x2]
            results.append({
                "face_img": face_cropped,
                "label": f"Face {i+1}"
            })
    return results

# -------------------------------
# Streamlit UI with Tabs
# -------------------------------
st.set_page_config(page_title="Facial Emotion Detector", layout="centered")
st.title("😊 Facial Emotion Recognition")
st.write("Detect emotions from uploaded images or live capture.")

# Tabs
tab1, tab2 = st.tabs(["📤 Upload Image", "📷 Capture from Webcam"])

# --- TAB 1: Upload Image ---
with tab1:
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"], key="upload")
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        image_rgb = np.array(image)

        if image_rgb.ndim == 2:  # Grayscale
            image_rgb = cv2.cvtColor(image_rgb, cv2.COLOR_GRAY2RGB)

        st.image(image, caption="Uploaded Image", use_column_width=True)

        # Process image
        results = process_image(image_rgb)

        for result in results:
            face_img = result["face_img"]
            label = result["label"]

            # Predict
            pred = predict_emotion(face_img)
            top_idx = np.argmax(pred)
            emotion = idx_to_label[top_idx]
            confidence = pred[top_idx]

            # Display
            st.markdown(f"### {label}")
            col1, col2 = st.columns([1, 2])

            with col1:
                st.image(face_img, caption="Detected Face", width=150)

            with col2:
                st.markdown(f"**Emotion:** `{emotion.title()}`")
                st.markdown(f"**Confidence:** `{confidence:.2%}`")

                # Bar chart
                fig, ax = plt.subplots(figsize=(6, 3))
                colors = ["lightblue"] * len(pred)
                colors[top_idx] = "skyblue"
                ax.bar(labels, pred, color=colors)
                ax.set_ylim(0, 1)
                ax.set_ylabel("Probability")
                ax.set_title("Emotion Probabilities")
                plt.xticks(rotation=45)
                st.pyplot(fig)

# --- TAB 2: Capture from Webcam ---
with tab2:
    st.write("Click the camera below to take a photo.")
    camera_input = st.camera_input("Take a photo", key="camera")

    if camera_input is not None:
        # Convert to numpy array
        image = Image.open(camera_input)
        image_rgb = np.array(image)

        if image_rgb.ndim == 2:
            image_rgb = cv2.cvtColor(image_rgb, cv2.COLOR_GRAY2RGB)

        st.image(image_rgb, caption="Captured Image", use_column_width=True)

        # Process image
        results = process_image(image_rgb)

        for result in results:
            face_img = result["face_img"]
            label = result["label"]

            # Predict
            pred = predict_emotion(face_img)
            top_idx = np.argmax(pred)
            emotion = idx_to_label[top_idx]
            confidence = pred[top_idx]

            # Display
            st.markdown(f"### {label}")
            col1, col2 = st.columns([1, 2])

            with col1:
                st.image(face_img, caption="Detected Face", width=150)

            with col2:
                st.markdown(f"**Emotion:** `{emotion.title()}`")
                st.markdown(f"**Confidence:** `{confidence:.2%}`")

                # Bar chart
                fig, ax = plt.subplots(figsize=(6, 3))
                colors = ["lightblue"] * len(pred)
                colors[top_idx] = "skyblue"
                ax.bar(labels, pred, color=colors)
                ax.set_ylim(0, 1)
                ax.set_ylabel("Probability")
                ax.set_title("Emotion Probabilities")
                plt.xticks(rotation=45)
                st.pyplot(fig)

# -------------------------------
# Footer
# -------------------------------
st.markdown("---")
st.caption("Powered by MobileNetV2 + FER+ Dataset | 🚀 Built with Streamlit")