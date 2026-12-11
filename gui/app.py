from __future__ import annotations

import hashlib
import io
from pathlib import Path

import joblib
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

IMAGE_SIZE = (128, 128)
ORIENTATIONS = 9
PIXELS_PER_CELL = (8, 8)
CELLS_PER_BLOCK = (2, 2)
COLOR_BINS = 32

FLOWER_STYLE = {
    "daisy": {"icon": "🌼"},
    "dandelion": {"icon": "🌾"},
    "rose": {"icon": "🌹"},
    "sunflower": {"icon": "🌻"},
    "tulip": {"icon": "🌷"},
}
TEXT_STYLE = {
    "ham": {"icon": "✅"},
    "spam": {"icon": "🚫"},
}

SPAM_EXAMPLE = "Congratulations! You have won a free ticket to the Bahamas. Click here to claim now!"
HAM_EXAMPLE = "We have a meeting tomorrow at 10am. Please be prepared with the report."


def _rgb2gray(pixels: np.ndarray) -> np.ndarray:
    weights = np.array([0.2125, 0.7154, 0.0721], dtype=pixels.dtype)
    return np.tensordot(pixels[..., :3], weights, axes=([-1], [0]))


def _channel_gradient(channel: np.ndarray):
    gradient_row = np.empty(channel.shape, dtype=channel.dtype)
    gradient_row[0, :] = 0
    gradient_row[-1, :] = 0
    gradient_row[1:-1, :] = channel[2:, :] - channel[:-2, :]
    gradient_column = np.empty(channel.shape, dtype=channel.dtype)
    gradient_column[:, 0] = 0
    gradient_column[:, -1] = 0
    gradient_column[:, 1:-1] = channel[:, 2:] - channel[:, :-2]
    return gradient_row, gradient_column


def _normalize_block(block: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    out = block / np.sqrt(np.sum(block**2) + eps**2)
    out = np.minimum(out, 0.2)
    return out / np.sqrt(np.sum(out**2) + eps**2)


def _fill_orientation_histogram(
    gradient_columns,
    gradient_rows,
    cell_columns,
    cell_rows,
    number_of_cells_columns,
    number_of_cells_rows,
    orientation_histogram,
):
    gradient_columns = np.asarray(gradient_columns)
    gradient_rows = np.asarray(gradient_rows)
    magnitude = np.hypot(gradient_columns, gradient_rows)
    orientation = np.rad2deg(np.arctan2(gradient_rows, gradient_columns)) % 180
    per_bin = 180.0 / ORIENTATIONS
    bins = np.floor(orientation / per_bin).astype(np.intp)
    np.clip(bins, 0, ORIENTATIONS - 1, out=bins)
    denom = float(cell_rows * cell_columns)
    for row_index in range(number_of_cells_rows):
        row_start = row_index * cell_rows
        for column_index in range(number_of_cells_columns):
            column_start = column_index * cell_columns
            cell_bins = bins[
                row_start : row_start + cell_rows,
                column_start : column_start + cell_columns,
            ].ravel()
            cell_magnitude = magnitude[
                row_start : row_start + cell_rows,
                column_start : column_start + cell_columns,
            ].ravel()
            histogram = np.bincount(
                cell_bins, weights=cell_magnitude, minlength=ORIENTATIONS
            )
            orientation_histogram[row_index, column_index, :] = (
                histogram[:ORIENTATIONS] / denom
            )


def _compute_hog(gray: np.ndarray) -> np.ndarray:
    image = np.atleast_2d(gray).astype(np.float32, copy=False)
    gradient_row, gradient_column = _channel_gradient(image)
    size_row, size_column = image.shape[:2]
    cell_row, cell_column = PIXELS_PER_CELL
    block_row, block_column = CELLS_PER_BLOCK
    n_cells_row = int(size_row // cell_row)
    n_cells_column = int(size_column // cell_column)
    orientation_histogram = np.zeros(
        (n_cells_row, n_cells_column, ORIENTATIONS), dtype=float
    )
    _fill_orientation_histogram(
        gradient_column,
        gradient_row,
        cell_column,
        cell_row,
        n_cells_column,
        n_cells_row,
        orientation_histogram,
    )
    n_blocks_row = (n_cells_row - block_row) + 1
    n_blocks_column = (n_cells_column - block_column) + 1
    blocks = np.zeros(
        (n_blocks_row, n_blocks_column, block_row, block_column, ORIENTATIONS),
        dtype=image.dtype,
    )
    for row in range(n_blocks_row):
        for column in range(n_blocks_column):
            blocks[row, column, :] = _normalize_block(
                orientation_histogram[
                    row : row + block_row, column : column + block_column, :
                ]
            )
    return blocks.ravel()


GUI_DIR = Path(__file__).resolve().parent
REPO_ROOT = GUI_DIR.parent
IMAGE_MODELS_DIR = REPO_ROOT / "image_classification" / "models"
TEXT_MODEL_PATH = REPO_ROOT / "part_c_text" / "spam_model.joblib"
SAMPLE_DIR = REPO_ROOT / "image_classification" / "dataset" / "flowers"

IMAGE_MODEL_FILES = {
    "Logistic Regression": "best_logistic_model.pkl",
    "KNN": "best_knn_model.pkl",
    "K-Means (unsupervised)": "best_kmeans_model.pkl",
}
MODEL_OPTIONS = {
    "Logistic Regression": "Logistic Regression",
    "KNN": "KNN",
    "K-Means": "K-Means (unsupervised)",
}


def inject_css():
    st.markdown(
        """
        <style>
        .block-container { max-width: 1080px; padding-top: 2.2rem; padding-bottom: 3rem; }
        [data-testid="stHeader"] { background: transparent; }
        [data-testid="stAppDeployButton"],
        [data-testid="stToolbar"],
        [data-testid="stMainMenu"],
        footer { display: none !important; }
        [data-testid="stTabs"] button p { font-weight: 600; }
        [data-testid="stImage"] img { border-radius: 10px; }
        div[data-testid="stFileUploaderDropzone"] { border-radius: 12px; }
        div[data-testid="stProgress"] > div > div { border-radius: 999px; }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def load_artifact(path_str: str):
    return joblib.load(path_str)


@st.cache_data(show_spinner="Extracting image features...")
def extract_image_features(image_bytes: bytes) -> np.ndarray:
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = ImageOps.pad(image, IMAGE_SIZE)
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    hog_features = _compute_hog(_rgb2gray(pixels))
    color_features = np.concatenate(
        [
            np.histogram(pixels[:, :, channel], bins=COLOR_BINS, range=(0, 1))[0]
            for channel in range(3)
        ]
    )
    return np.concatenate([hog_features, color_features]).reshape(1, -1).astype(np.float32)


@st.cache_data(show_spinner=False)
def load_sample_images():
    samples = []
    if not SAMPLE_DIR.exists():
        return samples
    for class_dir in sorted(path for path in SAMPLE_DIR.iterdir() if path.is_dir()):
        files = sorted(class_dir.glob("*.jpg"))
        if files:
            chosen = files[len(files) // 2]
            with Image.open(chosen) as image:
                thumbnail = ImageOps.fit(
                    image.convert("RGB"), (240, 240), method=Image.LANCZOS
                )
                buffer = io.BytesIO()
                thumbnail.save(buffer, format="JPEG", quality=88)
            samples.append(
                (class_dir.name, chosen.name, chosen.read_bytes(), buffer.getvalue())
            )
    return samples


def predict_image(features: np.ndarray, model_name: str):
    scaler = load_artifact(str(IMAGE_MODELS_DIR / "scaler.pkl"))
    scaled = scaler.transform(features)

    if model_name == "K-Means (unsupervised)":
        pca = load_artifact(str(IMAGE_MODELS_DIR / "pca_transformer.pkl"))
        kmeans = load_artifact(str(IMAGE_MODELS_DIR / "best_kmeans_model.pkl"))
        mapping = load_artifact(str(IMAGE_MODELS_DIR / "cluster_labels.pkl"))
        cluster = int(kmeans.predict(pca.transform(scaled))[0])
        label = mapping.get(cluster, mapping.get(str(cluster), "unknown"))
        return label, None, cluster

    model = load_artifact(str(IMAGE_MODELS_DIR / IMAGE_MODEL_FILES[model_name]))
    label = model.predict(scaled)[0]
    probabilities = None
    if hasattr(model, "predict_proba"):
        row = model.predict_proba(scaled)[0]
        probabilities = dict(zip(model.classes_, row))
    return label, probabilities, None


def predict_text(text: str):
    model = load_artifact(str(TEXT_MODEL_PATH))
    label = model.predict([text])[0]
    probabilities = None
    if hasattr(model, "predict_proba"):
        row = model.predict_proba([text])[0]
        probabilities = dict(zip(model.classes_, row))
    return label, probabilities


def render_result(label, probabilities=None, note=None, footer=None):
    key = str(label)
    icon = FLOWER_STYLE.get(key, TEXT_STYLE.get(key, {})).get("icon", "✦")
    with st.container(border=True):
        top = st.columns([0.7, 2.9, 1.8])
        with top[0]:
            st.markdown(
                f"<div style='font-size:2rem;line-height:1.3'>{icon}</div>",
                unsafe_allow_html=True,
            )
        with top[1]:
            st.caption("Prediction")
            st.markdown(f"**{key.title()}**")
        if probabilities:
            best = max(float(value) for value in probabilities.values()) * 100
            with top[2]:
                st.caption("Confidence")
                st.markdown(f"#### {best:.1f}%")
        if probabilities:
            st.write("")
            ordered = sorted(
                probabilities.items(), key=lambda item: float(item[1]), reverse=True
            )
            for name, value in ordered:
                st.progress(
                    float(value),
                    text=f"{str(name).title()} — {float(value) * 100:.1f}%",
                )
        if note:
            st.caption(note)
        if footer:
            st.caption(footer)


def image_page():
    st.markdown("### Flower recognition")
    st.caption("HOG + color histogram features (8,196 values) mapped to five flower classes.")

    if not IMAGE_MODELS_DIR.exists():
        st.error(f"Image models directory not found: {IMAGE_MODELS_DIR}")
        return

    source = st.segmented_control(
        "Image source",
        ["Upload photo", "Sample gallery"],
        default="Upload photo",
        label_visibility="collapsed",
    )

    image_bytes = image_name = image_tag = None

    if source == "Sample gallery":
        samples = load_sample_images()
        if not samples:
            st.info("No sample images found in the dataset folder.")
        else:
            st.caption("Pick a sample image")
            columns = st.columns(len(samples))
            for column, (class_name, _file_name, _data, thumbnail) in zip(columns, samples):
                with column:
                    st.image(thumbnail, use_container_width=True)
                    selected = class_name == st.session_state.get("sample_class")
                    if st.button(
                        class_name.title(),
                        key=f"sample_{class_name}",
                        use_container_width=True,
                        type="primary" if selected else "secondary",
                    ):
                        st.session_state["sample_class"] = class_name
            chosen_class = st.session_state.get("sample_class")
            match = next((item for item in samples if item[0] == chosen_class), None)
            if match:
                image_bytes = match[2]
                image_name = match[1]
                image_tag = f"{match[0].title()} sample"
    else:
        uploaded = st.file_uploader(
            "Upload a flower photo",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            label_visibility="collapsed",
        )
        if uploaded is not None:
            image_bytes = uploaded.getvalue()
            image_name = uploaded.name
            image_tag = "Uploaded photo"

    if image_bytes is None:
        st.info("Upload a photo or switch to the sample gallery to try a model.")
        return

    try:
        with Image.open(io.BytesIO(image_bytes)) as preview:
            width, height = preview.size
    except Exception:
        width, height = 0, 0

    left, right = st.columns([1.05, 0.95], gap="large")

    with left:
        st.image(image_bytes, use_container_width=True)
        st.caption(f"{image_name} · {image_tag} · {width}×{height}px")

    with right:
        st.caption("Model")
        choice = st.segmented_control(
            "Model",
            list(MODEL_OPTIONS),
            default="Logistic Regression",
            label_visibility="collapsed",
        )
        model_name = MODEL_OPTIONS[choice or "Logistic Regression"]
        predict_clicked = st.button(
            "Classify image", type="primary", use_container_width=True
        )

        image_hash = hashlib.md5(image_bytes).hexdigest()
        result_key = f"{image_hash}:{model_name}"

        if predict_clicked:
            with st.spinner("Running the model..."):
                features = extract_image_features(image_bytes)
                label, probabilities, cluster = predict_image(features, model_name)
            st.session_state["image_result"] = {
                "key": result_key,
                "label": label,
                "probabilities": probabilities,
                "cluster": cluster,
                "model": model_name,
            }

        result = st.session_state.get("image_result")
        if result and result.get("key") == result_key:
            note = None
            if result.get("cluster") is not None:
                note = (
                    f"K-Means cluster {result['cluster']} maps to "
                    f"{str(result['label']).title()} by majority training label."
                )
            render_result(
                result["label"],
                result.get("probabilities"),
                note=note,
                footer=f"Model · {result.get('model')}",
            )
        else:
            st.caption("Choose a model and press Classify image.")


def text_page():
    st.markdown("### SMS spam detection")
    st.caption("TF-IDF + Logistic Regression labels a message as spam or ham.")

    if not TEXT_MODEL_PATH.exists():
        st.error(f"Text model not found: {TEXT_MODEL_PATH}")
        return

    st.session_state.setdefault("sms_text", "")
    left, right = st.columns([1.05, 0.95], gap="large")

    with left:
        st.caption("Quick examples")
        examples = st.columns(2)
        if examples[0].button("Spam example", use_container_width=True):
            st.session_state.sms_text = SPAM_EXAMPLE
        if examples[1].button("Normal example", use_container_width=True):
            st.session_state.sms_text = HAM_EXAMPLE

        text = st.text_area(
            "Message",
            key="sms_text",
            height=170,
            placeholder="Type or paste an SMS message...",
        )
        st.caption(f"{len(text.split())} words · {len(text)} characters")
        predict_clicked = st.button(
            "Classify message",
            type="primary",
            use_container_width=True,
            disabled=not text.strip(),
        )

    with right:
        text_hash = hashlib.md5(text.encode("utf-8")).hexdigest()
        if predict_clicked:
            with st.spinner("Running the model..."):
                label, probabilities = predict_text(text)
            st.session_state["text_result"] = {
                "key": text_hash,
                "label": label,
                "probabilities": probabilities,
            }

        result = st.session_state.get("text_result")
        if result and result.get("key") == text_hash:
            render_result(
                result["label"],
                result.get("probabilities"),
                footer="Model · TF-IDF + Logistic Regression",
            )
        else:
            st.info("Type a message or load an example, then press Classify message.")


def numerical_page():
    st.markdown("### Car price prediction")
    st.caption("Part A · numerical regression")

    with st.container(border=True):
        st.markdown("**Regression models are not saved yet**")
        st.write(
            "The numerical part currently contains preprocessing and EDA only. "
            "Once a regression pipeline is saved, this tab will load it and predict prices."
        )
        st.caption("Planned flow: encode categoricals · scale features · predict price")


def main():
    st.set_page_config(
        page_title="Machine Learning Project",
        page_icon="✦",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_css()

    st.markdown("### Machine Learning Project")
    st.caption(
        "Interactive demos for the flower image, SMS text and car price parts. "
        "Predictions use saved models only."
    )
    st.divider()

    image_tab, text_tab, numerical_tab = st.tabs(
        ["Flower images", "SMS text", "Car prices"]
    )
    with image_tab:
        image_page()
    with text_tab:
        text_page()
    with numerical_tab:
        numerical_page()

    st.divider()
    st.caption("Built with Streamlit · Models are loaded from disk · Nothing is retrained")


main()
