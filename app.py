from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image
from src.config import MODEL_DIR, RESULT_DIR, CLASS_NAMES, IMAGE_SIZE

st.set_page_config(page_title="Brain Tumor AI", page_icon="🧠", layout="wide")
st.markdown("""
<style>
.stApp {background:linear-gradient(135deg,#071526 0%,#102b46 55%,#071526 100%); color:#f4f8ff;}
.block-container {padding-top:2rem; max-width:1200px;}
.hero {padding:26px 30px; border:1px solid #244a69; border-radius:20px;
background:linear-gradient(110deg,#102c49,#16476a); margin-bottom:22px;}
.hero h1 {color:#ffffff; margin:0; font-size:34px;}
.hero p {color:#c6d9ea; margin:8px 0 0 0;}
div[data-testid="stMetric"] {background:#102c49; border:1px solid #244a69;
padding:16px; border-radius:14px;}
</style>
""", unsafe_allow_html=True)
st.markdown("""
<div class="hero">
<h1>🧠 Brain Tumor Classification</h1>
<p>Deep Learning Lab · MRI Image Classification · Academic Prototype</p>
</div>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model(name):
    path = MODEL_DIR / f"{name.lower()}.keras"
    return tf.keras.models.load_model(path) if path.exists() else None

def prepare_image(pil_image):
    img = pil_image.convert("L").resize(IMAGE_SIZE)
    arr = np.asarray(img, dtype=np.float32)
    arr = np.stack([arr, arr, arr], axis=-1)
    return arr[None, ...]

tab1, tab2, tab3 = st.tabs(["🔍 Predict MRI", "📊 Model Results", "ℹ️ About"])
with tab1:
    left, right = st.columns([1, 1.15], gap="large")
    with left:
        st.subheader("Upload MRI scan")
        uploaded = st.file_uploader("Choose an MRI image", type=["png", "jpg", "jpeg", "bmp"])
        selected = st.selectbox("Select trained model", ["MobileNetV2", "CNN", "ANN"])
        if uploaded:
            pil_image = Image.open(uploaded)
            st.image(pil_image, caption="Uploaded MRI image", use_container_width=True)
    with right:
        st.subheader("Prediction")
        if uploaded and st.button("✨ Predict Tumor Category", type="primary", use_container_width=True):
            model = load_model(selected)
            if model is None:
                st.error("Trained model not found. Run python train.py first.")
            else:
                probs = model.predict(prepare_image(Image.open(uploaded)), verbose=0)[0]
                winner = int(np.argmax(probs))
                st.success(f"Predicted category: {CLASS_NAMES[winner]}")
                st.metric("Model confidence", f"{probs[winner] * 100:.2f}%")
                st.write("Class probability scores")
                for label, score in zip(CLASS_NAMES, probs):
                    st.progress(float(score), text=f"{label}: {score*100:.2f}%")
                st.caption("Educational model prediction only — not a medical diagnosis.")
        elif not uploaded:
            st.info("Upload an MRI image to enable prediction.")

with tab2:
    st.subheader("Evaluation and model comparison")
    path = RESULT_DIR / "model_comparison.csv"
    if path.exists():
        df = pd.read_csv(path)
        c1, c2, c3 = st.columns(3)
        c1.metric("Models evaluated", len(df))
        c2.metric("Best accuracy", f"{df['accuracy'].max()*100:.2f}%")
        c3.metric("Best macro F1", f"{df['macro_f1'].max():.3f}")
        st.dataframe(df, use_container_width=True)
        st.bar_chart(df.set_index("model")[["accuracy", "macro_f1"]])
        chosen = st.selectbox("View model plots", df["model"].tolist())
        curve = RESULT_DIR / f"{chosen}_learning_curves.png"
        matrix = RESULT_DIR / f"{chosen}_confusion_matrix.png"
        if curve.exists():
            st.image(str(curve), caption=f"{chosen} learning curves", use_container_width=True)
        if matrix.exists():
            st.image(str(matrix), caption=f"{chosen} confusion matrix", width=560)
        error_csv = RESULT_DIR / f"{chosen}_failure_cases.csv"
        if error_csv.exists():
            st.subheader("Error analysis — misclassified test cases")
            st.dataframe(pd.read_csv(error_csv), use_container_width=True)
            st.caption("Only actual test errors are listed. Never invent failure cases.")
    else:
        st.warning("Results are not available yet. Train the models first.")

with tab3:
    st.subheader("Project information")
    st.write("Three-class academic MRI image classifier: Meningioma, Glioma and Pituitary.")
    st.write("Models: ANN baseline, custom CNN and MobileNetV2 transfer learning.")
    st.write("Dataset: Jun Cheng Brain Tumor Dataset, Figshare, DOI 10.6084/m9.figshare.1512427.")
    st.write("Dataset licence: CC BY 4.0; cite the dataset and original research.")
    st.warning("Not validated for clinical diagnosis, screening or treatment decisions.")
