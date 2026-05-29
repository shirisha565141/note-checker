"""Note Checker - Fake Currency Detection Streamlit App."""
import os
import pickle
import io

import cv2
import numpy as np
import streamlit as st
from PIL import Image

MODEL_PATH = "model.pkl"
IMG_SIZE = (128, 128)


def preprocess_image(image_bgr: np.ndarray) -> np.ndarray:
    """Resize, denoise, and normalize an image for feature extraction."""
    resized = cv2.resize(image_bgr, IMG_SIZE)
    blurred = cv2.GaussianBlur(resized, (5, 5), 0)
    return blurred


def extract_features(image_bgr: np.ndarray) -> np.ndarray:
    """Extract a combined feature vector: color histogram + edge histogram + HOG-like stats."""
    processed = preprocess_image(image_bgr)

    # Color histogram in HSV space
    hsv = cv2.cvtColor(processed, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
    cv2.normalize(hist, hist)
    color_feat = hist.flatten()

    # Edge density features
    gray = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    edge_hist, _ = np.histogram(edges, bins=16, range=(0, 256))
    edge_feat = edge_hist.astype("float32")
    if edge_feat.sum() > 0:
        edge_feat /= edge_feat.sum()

    # Basic intensity stats
    stats = np.array([
        gray.mean(), gray.std(),
        np.median(gray), edges.mean(),
    ], dtype="float32")

    return np.concatenate([color_feat, edge_feat, stats])


@st.cache_resource
def load_model(path: str = MODEL_PATH):
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def predict(model, features: np.ndarray):
    features = features.reshape(1, -1)
    pred = model.predict(features)[0]
    confidence = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(features)[0]
        classes = list(model.classes_)
        confidence = float(proba[classes.index(pred)])
    return pred, confidence


def main():
    st.set_page_config(page_title="Note Checker", page_icon="💵", layout="centered")
    st.title("💵 Note Checker")
    st.caption("Fake currency detection using OpenCV + Machine Learning")

    model = load_model()
    if model is None:
        st.error(
            "No trained model found. Please run `python train_model.py` first to "
            "generate `model.pkl`."
        )
        st.stop()

    uploaded = st.file_uploader(
        "Upload an image of a currency note",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
    )

    if uploaded is None:
        st.info("Upload a note image to begin.")
        return

    pil_image = Image.open(io.BytesIO(uploaded.read())).convert("RGB")
    st.image(pil_image, caption="Uploaded note", use_container_width=True)

    image_bgr = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

    with st.spinner("Analyzing note..."):
        features = extract_features(image_bgr)
        label, confidence = predict(model, features)

    label_str = str(label).lower()
    is_real = label_str in {"real", "1", "true", "genuine"}

    st.subheader("Result")
    if is_real:
        st.success(f"✅ The note appears to be **REAL**")
    else:
        st.error(f"⚠️ The note appears to be **FAKE**")

    if confidence is not None:
        st.metric("Confidence", f"{confidence * 100:.2f}%")
        st.progress(min(max(confidence, 0.0), 1.0))
    else:
        st.caption("Model does not expose probability scores.")

    with st.expander("Debug info"):
        st.write({"raw_label": str(label), "feature_size": int(features.shape[0])})


if __name__ == "__main__":
    main()
