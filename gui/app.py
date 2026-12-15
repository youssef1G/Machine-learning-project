from __future__ import annotations

import hashlib
import io
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps


def _ensure_sklearn_ensemble() -> None:
    try:
        import sklearn.ensemble  # noqa: F401
        return
    except Exception:
        pass

    import os
    import types

    for key in [
        k
        for k in list(sys.modules)
        if k == "sklearn.ensemble" or k.startswith("sklearn.ensemble.")
    ]:
        sys.modules.pop(key, None)

    import sklearn

    package = types.ModuleType("sklearn.ensemble")
    package.__path__ = [os.path.join(os.path.dirname(sklearn.__file__), "ensemble")]
    sys.modules["sklearn.ensemble"] = package

    from sklearn.ensemble._forest import RandomForestClassifier, RandomForestRegressor
    from sklearn.ensemble._stacking import StackingClassifier, StackingRegressor

    package.RandomForestClassifier = RandomForestClassifier
    package.RandomForestRegressor = RandomForestRegressor
    package.StackingClassifier = StackingClassifier
    package.StackingRegressor = StackingRegressor

    hist_gb = types.ModuleType(
        "sklearn.ensemble._hist_gradient_boosting.gradient_boosting"
    )

    class BaseHistGradientBoosting:
        pass

    hist_gb.BaseHistGradientBoosting = BaseHistGradientBoosting
    hist_gb.HistGradientBoostingClassifier = type(
        "HistGradientBoostingClassifier", (), {}
    )
    hist_gb.HistGradientBoostingRegressor = type(
        "HistGradientBoostingRegressor", (), {}
    )
    sys.modules[
        "sklearn.ensemble._hist_gradient_boosting.gradient_boosting"
    ] = hist_gb


_ensure_sklearn_ensemble()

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
CAR_MODEL_PATH = REPO_ROOT / "Numerical_Regression" / "car_price_model.joblib"
CAR_META_PATH = REPO_ROOT / "Numerical_Regression" / "car_price_model_meta.json"
SAMPLE_DIR = REPO_ROOT / "image_classification" / "dataset" / "flowers"

# The text model pipeline stores a reference to part_c_text/text_cleaning.py,
# so that folder must be importable before the model is unpickled.
TEXT_UTILS_DIR = REPO_ROOT / "part_c_text"
if str(TEXT_UTILS_DIR) not in sys.path:
    sys.path.insert(0, str(TEXT_UTILS_DIR))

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


TEXT_MODEL_LABELS = {
    "LogisticRegression": "Logistic Regression",
    "LinearSVC": "Linear SVM",
    "SVC": "SVM",
    "KNeighborsClassifier": "KNN",
}


@st.cache_resource(show_spinner=False)
def text_model_label() -> str:
    model = load_artifact(str(TEXT_MODEL_PATH))
    step = model.named_steps.get("classifier") if hasattr(model, "named_steps") else model
    name = type(step).__name__
    return TEXT_MODEL_LABELS.get(name, name)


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

    if not TEXT_MODEL_PATH.exists():
        st.error(f"Text model not found: {TEXT_MODEL_PATH}")
        return

    model_label = text_model_label()
    st.caption(f"TF-IDF + {model_label} labels a message as spam or ham.")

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
                footer=f"Model · TF-IDF + {model_label}",
            )
        else:
            st.info("Type a message or load an example, then press Classify message.")


@st.cache_data(show_spinner=False)
def load_car_meta(path_str: str):
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


def build_car_frame(values: dict, current_year: int) -> pd.DataFrame:
    age = max(current_year - int(values["model_year"]), 0)
    return pd.DataFrame(
        [
            {
                "milage": float(values["milage"]),
                "horsepower": float(values["horsepower"]),
                "cylinders": float(values["cylinders"]),
                "turbo": int(values["turbo"]),
                "engine_size": float(values["engine_size"]),
                "car_age": float(age),
                "mileage_per_year": float(values["milage"]) / max(age, 1),
                "brand": values["brand"],
                "fuel_type": values["fuel_type"],
                "ext_col": values["ext_col"],
                "int_col": values["int_col"],
                "accident": values["accident"],
                "clean_title": values["clean_title"],
                "transmission_type": values["transmission_type"],
                "model_family": values["model_family"],
            }
        ]
    )


def numerical_page():
    st.markdown("### Car price prediction")
    st.caption("Part A · uses the saved regressor from the car price notebook.")

    if not CAR_MODEL_PATH.exists() or not CAR_META_PATH.exists():
        st.error("The saved car price model or its metadata is missing.")
        return

    meta = load_car_meta(str(CAR_META_PATH))
    numeric = meta["numeric"]
    options = meta["options"]
    metrics = meta["metrics"]

    left, right = st.columns([1.55, 1.0], gap="large")

    with left:
        with st.form("car_price_form", border=True):
            st.markdown("**Car details**")

            row_one = st.columns(2)
            brand_options = options["brand"]
            brand_default = brand_options.index("Ford") if "Ford" in brand_options else 0
            brand = row_one[0].selectbox(
                "Brand",
                brand_options,
                index=brand_default,
            )
            model_family_options = options["model_family"]
            model_family_default = (
                model_family_options.index("f-150")
                if "f-150" in model_family_options
                else 0
            )
            model_family = row_one[1].selectbox(
                "Model family",
                model_family_options,
                index=model_family_default,
                format_func=str.title,
            )

            row_two = st.columns(2)
            model_year = row_two[0].slider(
                "Model year",
                int(numeric["model_year"]["min"]),
                int(numeric["model_year"]["max"]),
                int(numeric["model_year"]["default"]),
            )
            milage = row_two[1].slider(
                "Mileage (mi)",
                int(numeric["milage"]["min"]),
                int(numeric["milage"]["max"]),
                int(numeric["milage"]["default"]),
                step=1000,
            )

            row_three = st.columns(2)
            horsepower = row_three[0].slider(
                "Horsepower",
                int(numeric["horsepower"]["min"]),
                int(numeric["horsepower"]["max"]),
                int(numeric["horsepower"]["default"]),
                step=5,
            )
            engine_size = row_three[1].slider(
                "Engine size (L)",
                float(numeric["engine_size"]["min"]),
                float(numeric["engine_size"]["max"]),
                float(numeric["engine_size"]["default"]),
                step=0.1,
            )

            row_four = st.columns(2)
            cylinders = row_four[0].selectbox("Cylinders", [3, 4, 5, 6, 8, 10, 12], index=3)
            turbo = row_four[1].checkbox("Turbocharged", value=False)

            row_five = st.columns(2)
            fuel_type = row_five[0].selectbox("Fuel type", options["fuel_type"])
            transmission_type = row_five[1].selectbox(
                "Transmission", options["transmission_type"]
            )

            row_six = st.columns(2)
            ext_col = row_six[0].selectbox("Exterior color", options["ext_col"])
            int_col = row_six[1].selectbox("Interior color", options["int_col"])

            row_seven = st.columns(2)
            accident = row_seven[0].selectbox("Accident history", options["accident"])
            clean_title = row_seven[1].selectbox("Clean title", options["clean_title"])

            submitted = st.form_submit_button(
                "Estimate price", type="primary", use_container_width=True
            )

    values = {
        "brand": brand,
        "model_family": model_family,
        "model_year": model_year,
        "milage": milage,
        "horsepower": horsepower,
        "engine_size": engine_size,
        "cylinders": cylinders,
        "turbo": turbo,
        "fuel_type": fuel_type,
        "transmission_type": transmission_type,
        "ext_col": ext_col,
        "int_col": int_col,
        "accident": accident,
        "clean_title": clean_title,
    }
    values_key = hashlib.md5(
        json.dumps(values, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()

    if submitted:
        frame = build_car_frame(values, int(meta["current_year"]))
        with st.spinner("Running the model..."):
            model = load_artifact(str(CAR_MODEL_PATH))
            price = float(np.expm1(model.predict(frame)[0]))
        st.session_state["car_result"] = {"key": values_key, "price": price}

    with right:
        st.caption("Saved model")
        st.markdown(f"**{meta['model_name']}**")
        metric_columns = st.columns(3)
        metric_columns[0].metric("Test MAE", f"${metrics['mae']:,.0f}")
        metric_columns[1].metric("Test RMSE", f"${metrics['rmse']:,.0f}")
        metric_columns[2].metric("Test R²", f"{metrics['r2']:.2f}")
        st.caption(
            f"Trained on {meta['rows']['train']:,} cars · "
            f"tested on {meta['rows']['test']:,} held-out cars"
        )
        st.divider()

        result = st.session_state.get("car_result")
        if result and result.get("key") == values_key:
            with st.container(border=True):
                st.caption("Estimated price")
                st.markdown(
                    "<div style='font-size:2.4rem;font-weight:700;line-height:1.2'>"
                    f"${result['price']:,.0f}</div>",
                    unsafe_allow_html=True,
                )
                low = max(result["price"] - metrics["mae"], 0)
                high = result["price"] + metrics["mae"]
                st.caption(
                    f"Typical error range · ${low:,.0f} – ${high:,.0f} (±1 test MAE)"
                )
                st.caption("Log-price prediction converted back to dollars.")
        else:
            st.info("Fill in the car details and press Estimate price.")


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
