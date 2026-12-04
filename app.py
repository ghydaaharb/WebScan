import os
import sqlite3
import tempfile
from datetime import datetime

import numpy as np
import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="WebScan | Visual Phishing Detection",
    page_icon="🛡️",
    layout="wide",
)

# ---------- Styling ----------
st.markdown(
    """
    <style>
    .stApp { background: #f5f7fb; }
    .block-container { padding-top: 2rem; max-width: 1120px; }
    .hero {
        background: linear-gradient(120deg, #102a43, #174a70);
        padding: 1.7rem 2rem; border-radius: 18px; color: white;
        margin-bottom: 1.4rem;
    }
    .hero h1 { color: white; margin: 0; font-size: 2.15rem; }
    .hero p { color: #d9e8f4; margin: .45rem 0 0 0; }
    .result {
        padding: 1.2rem 1.35rem; border-radius: 14px;
        background: white; border: 1px solid #dce5ef;
    }
    .small-note { color: #64748b; font-size: .88rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "webscan_model.pkcls")
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "webscan_history.db")


def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scanned_at TEXT NOT NULL,
                file_name TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL
            )"""
        )


@st.cache_resource(show_spinner="Loading the trained model and SqueezeNet...")
def load_detector():
    import pickle
    from orangecontrib.imageanalytics.image_embedder import ImageEmbedder

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    embedder = ImageEmbedder(model="squeezenet")
    return model, embedder


def classify_image(uploaded_file):
    from Orange.data import Table
    from Orange.base import Model

    model, embedder = load_detector()

    # Save a normalized RGB copy temporarily; Orange's embedder accepts image paths.
    image = Image.open(uploaded_file).convert("RGB")
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as temp:
        temp_path = temp.name
    try:
        image.save(temp_path, format="PNG")
        features = np.asarray(embedder([temp_path]), dtype=float)
    finally:
        try:
            os.remove(temp_path)
        except OSError:
            pass

    if features.ndim == 1:
        features = features.reshape(1, -1)

    # The saved Orange domain includes one class variable and five meta columns.
    class_values = list(model.domain.class_var.values)
    y_unknown = np.full((1, 1), np.nan)
    meta_count = len(model.domain.metas)
    metas = np.full((1, meta_count), "", dtype=object)
    data = Table.from_numpy(model.domain, X=features, Y=y_unknown, metas=metas)

    predicted_values = np.asarray(model(data)).reshape(-1)
    predicted_index = int(round(float(predicted_values[0])))
    predicted_index = max(0, min(predicted_index, len(class_values) - 1))
    predicted_label = str(class_values[predicted_index]).lower()

    confidence = None
    try:
        probabilities = np.asarray(model(data, ret=Model.Probs), dtype=float)
        if probabilities.ndim == 1:
            probabilities = probabilities.reshape(1, -1)
        confidence = float(probabilities[0, predicted_index])
    except Exception:
        # Keep the classification usable if this Orange model does not expose probabilities.
        confidence = None

    return image, predicted_label, confidence


def save_scan(file_name, prediction, confidence):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO scans (scanned_at, file_name, prediction, confidence) VALUES (?, ?, ?, ?)",
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                file_name,
                prediction,
                confidence,
            ),
        )


def read_history():
    with sqlite3.connect(DB_PATH) as conn:
        return conn.execute(
            "SELECT scanned_at, file_name, prediction, confidence "
            "FROM scans ORDER BY id DESC LIMIT 50"
        ).fetchall()


init_db()

st.markdown(
    """
    <div class="hero">
        <h1>🛡️ WebScan</h1>
        <p>Visual phishing-page screening using image-based machine learning</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.warning(
    "WebScan analyzes the visual appearance of the uploaded screenshot only. "
    "It does not inspect the website URL, source code, redirects, or live page behavior."
)

left, right = st.columns([1.05, 0.95], gap="large")

with left:
    st.subheader("Upload a webpage screenshot")
    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["png", "jpg", "jpeg"],
        help="Upload a screenshot of the webpage you want to screen.",
    )

    if uploaded_file is not None:
        preview = Image.open(uploaded_file).convert("RGB")
        st.image(preview, caption=uploaded_file.name, use_container_width=True)

    analyze = st.button(
        "Analyze Image",
        type="primary",
        use_container_width=True,
        disabled=uploaded_file is None,
    )

with right:
    st.subheader("Analysis result")
    if analyze and uploaded_file is not None:
        try:
            with st.spinner("Analyzing the screenshot..."):
                image, prediction, confidence = classify_image(uploaded_file)
                save_scan(uploaded_file.name, prediction, confidence)

            if prediction == "phishing":
                st.error("⚠️ Potential phishing page")
                st.markdown(
                    '<div class="result"><h3 style="color:#b42318;">Phishing</h3>'
                    '<p>This screenshot was classified as phishing by the trained visual model.</p></div>',
                    unsafe_allow_html=True,
                )
            elif prediction == "legitimate":
                st.success("✓ Classified as legitimate")
                st.markdown(
                    '<div class="result"><h3 style="color:#067647;">Legitimate</h3>'
                    '<p>This screenshot was classified as legitimate by the trained visual model.</p></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.info(f"Model prediction: {prediction}")

            if confidence is not None and np.isfinite(confidence):
                st.metric("Model confidence", f"{confidence * 100:.1f}%")
            else:
                st.caption("The model did not return a probability score for this prediction.")

            st.caption(
                "The confidence value, when available, is the model's class score/probability; "
                "it is not a guarantee that a website is safe."
            )
            st.info(
                "Why this result? The model compares the screenshot's SqueezeNet visual "
                "features with patterns learned during training. It does not identify or verify "
                "the actual URL or website owner."
            )
        except Exception as exc:
            st.error("The image could not be analyzed.")
            st.code(f"{type(exc).__name__}: {exc}")
            st.caption(
                "If this is the first run, check that webscan_model.pkcls is beside app.py "
                "and that Orange/SqueezeNet dependencies are installed in the active .venv."
            )
    else:
        st.markdown(
            '<div class="result"><h3>Ready to analyze</h3>'
            '<p>Upload a PNG or JPG screenshot, then select <b>Analyze Image</b>.</p></div>',
            unsafe_allow_html=True,
        )

st.divider()
st.subheader("Recent scan history")
history = read_history()
if history:
    rows = []
    for scanned_at, file_name, prediction, confidence in history:
        rows.append(
            {
                "Date & time": scanned_at,
                "File": file_name,
                "Result": prediction.title(),
                "Confidence": f"{confidence * 100:.1f}%" if confidence is not None else "N/A",
            }
        )
    st.dataframe(rows, use_container_width=True, hide_index=True)
else:
    st.caption("No scans have been saved yet.")

st.markdown(
    '<p class="small-note">WebScan is a research/demo screening tool, not a security guarantee. '
    'Do not enter passwords or sensitive information on the basis of this result.</p>',
    unsafe_allow_html=True,
)
