from __future__ import annotations

import hashlib
import html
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
    "daisy": {"icon": "🌼", "color": "#fbbf24"},
    "dandelion": {"icon": "🌾", "color": "#f59e0b"},
    "rose": {"icon": "🌹", "color": "#fb7185"},
    "sunflower": {"icon": "🌻", "color": "#facc15"},
    "tulip": {"icon": "🌷", "color": "#ec4899"},
}
TEXT_STYLE = {
    "ham": {"icon": "✅", "color": "#34d399"},
    "spam": {"icon": "🚫", "color": "#fb7185"},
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
PAGES = {
    "Image · Flowers": "image",
    "Text · SMS": "text",
    "Numerical · Cars": "numerical",
}


def _render_html(markup: str):
    compact = "".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def inject_css():
    st.markdown(
        """
        <style>
        :root {
            --bg: #080b16;
            --surface: rgba(20, 27, 48, 0.72);
            --border: rgba(148, 163, 184, 0.16);
            --text: #e8ecf7;
            --muted: #94a3b8;
            --violet: #8b5cf6;
            --pink: #ec4899;
            --cyan: #22d3ee;
            --green: #34d399;
        }

        html, body, [class*="css"], .stApp, .stMarkdown, input, textarea, button {
            font-family: 'Segoe UI', system-ui, -apple-system, 'Helvetica Neue', sans-serif;
        }

        .stApp {
            background:
                radial-gradient(1100px 560px at 8% -12%, rgba(139, 92, 246, 0.18), transparent 55%),
                radial-gradient(900px 520px at 98% 0%, rgba(34, 211, 238, 0.12), transparent 52%),
                radial-gradient(820px 620px at 50% 112%, rgba(236, 72, 153, 0.12), transparent 56%),
                #080b16;
            color: var(--text);
        }

        [data-testid="stHeader"] { background: transparent; }
        #MainMenu, footer { visibility: hidden; }
        [data-testid="stAppDeployButton"],
        [data-testid="stToolbar"],
        [data-testid="stMainMenu"] { display: none !important; }

        .block-container {
            max-width: 1180px;
            padding-top: 2.2rem;
            padding-bottom: 3rem;
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0c1124 0%, #080b16 100%);
            border-right: 1px solid var(--border);
        }
        [data-testid="stSidebar"] .block-container { padding-top: 1.4rem; }

        .brand {
            display: flex;
            align-items: center;
            gap: 12px;
            padding: 6px 2px 18px;
        }
        .brand-mark {
            width: 42px;
            height: 42px;
            display: grid;
            place-items: center;
            border-radius: 13px;
            font-size: 20px;
            background: linear-gradient(135deg, #8b5cf6, #ec4899);
            box-shadow: 0 14px 30px -14px rgba(139, 92, 246, 0.9);
        }
        .brand-title {
            font-family: 'Segoe UI Semibold', 'Segoe UI', system-ui, sans-serif;
            font-size: 1.12rem;
            font-weight: 700;
            color: #f8fafc;
            letter-spacing: -0.02em;
            line-height: 1.1;
        }
        .brand-sub {
            font-size: 0.66rem;
            letter-spacing: 0.16em;
            text-transform: uppercase;
            color: var(--muted);
            margin-top: 2px;
        }

        [data-testid="stSidebar"] [data-testid="stRadioGroup"] {
            display: flex;
            flex-direction: column;
            gap: 6px;
        }
        [data-testid="stSidebar"] [data-testid="stRadioGroup"] > div { margin: 0; }
        [data-testid="stSidebar"] [data-testid="stRadioOption"] {
            display: flex;
            align-items: center;
            width: 100%;
            padding: 10px 12px;
            border-radius: 10px;
            border: 1px solid transparent;
            background: transparent;
            transition: background 0.16s ease, border-color 0.16s ease;
            cursor: pointer;
        }
        [data-testid="stSidebar"] [data-testid="stRadioOption"]:hover {
            background: rgba(139, 92, 246, 0.1);
            border-color: rgba(139, 92, 246, 0.35);
        }
        [data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {
            background: linear-gradient(135deg, rgba(139, 92, 246, 0.24), rgba(34, 211, 238, 0.1));
            border-color: rgba(139, 92, 246, 0.55);
        }
        [data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child {
            display: none;
        }
        [data-testid="stSidebar"] [data-testid="stRadioOption"] p {
            font-weight: 600;
            font-size: 0.88rem;
            margin: 0;
        }

        .side-label {
            font-size: 0.64rem;
            letter-spacing: 0.18em;
            text-transform: uppercase;
            color: var(--muted);
            margin: 20px 0 10px;
        }
        .status-row {
            display: flex;
            align-items: center;
            gap: 9px;
            padding: 7px 0;
            font-size: 0.82rem;
            color: #cbd5e1;
        }
        .dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            flex: 0 0 8px;
        }
        .dot.ready {
            background: var(--green);
            box-shadow: 0 0 0 4px rgba(52, 211, 153, 0.12);
        }
        .dot.pending {
            background: #fbbf24;
            box-shadow: 0 0 0 4px rgba(251, 191, 36, 0.12);
        }
        .side-foot {
            margin-top: 22px;
            padding-top: 16px;
            border-top: 1px solid var(--border);
            font-size: 0.72rem;
            line-height: 1.6;
            color: var(--muted);
        }

        .hero {
            position: relative;
            padding: 26px 28px;
            border-radius: 18px;
            border: 1px solid rgba(148, 163, 184, 0.16);
            background:
                radial-gradient(600px 220px at 0% 0%, rgba(139, 92, 246, 0.2), transparent 62%),
                linear-gradient(135deg, rgba(20, 27, 48, 0.94), rgba(11, 16, 31, 0.9));
            box-shadow: 0 40px 90px -48px rgba(0, 0, 0, 0.95);
            overflow: hidden;
            margin-bottom: 24px;
        }
        .hero::after {
            content: "";
            position: absolute;
            inset: 0;
            background: radial-gradient(420px 220px at 92% 16%, rgba(34, 211, 238, 0.14), transparent 62%);
            pointer-events: none;
        }
        .hero-eyebrow {
            font-size: 0.68rem;
            letter-spacing: 0.22em;
            text-transform: uppercase;
            color: #a5b4fc;
            font-weight: 600;
        }
        .hero-title {
            font-family: 'Segoe UI Semibold', 'Segoe UI', system-ui, sans-serif;
            font-size: 2.1rem;
            line-height: 1.08;
            letter-spacing: -0.03em;
            margin: 8px 0 8px;
            color: #f8fafc;
        }
        .hero-title span {
            background: linear-gradient(90deg, #a78bfa 0%, #22d3ee 55%, #f472b6 100%);
            -webkit-background-clip: text;
            background-clip: text;
            color: transparent;
        }
        .hero-sub {
            max-width: 720px;
            font-size: 0.95rem;
            line-height: 1.65;
            color: #aab4c8;
            margin: 0;
        }
        .chip-row {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin-top: 18px;
            position: relative;
            z-index: 1;
        }
        .chip {
            font-size: 0.68rem;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            padding: 6px 11px;
            border-radius: 999px;
            border: 1px solid rgba(148, 163, 184, 0.2);
            background: rgba(255, 255, 255, 0.03);
            color: #cbd5e1;
            font-weight: 500;
        }
        .chip.accent {
            border-color: rgba(139, 92, 246, 0.5);
            background: rgba(139, 92, 246, 0.12);
            color: #ddd6fe;
        }

        .field-label {
            font-size: 0.66rem;
            letter-spacing: 0.18em;
            text-transform: uppercase;
            color: var(--muted);
            font-weight: 600;
            margin: 4px 0 10px;
        }

        .result-card {
            position: relative;
            border-radius: 20px;
            border: 1px solid rgba(148, 163, 184, 0.18);
            background: linear-gradient(160deg, rgba(24, 32, 56, 0.96), rgba(12, 17, 33, 0.94));
            padding: 22px;
            overflow: hidden;
            box-shadow: 0 30px 70px -40px rgba(0, 0, 0, 0.95);
            margin-top: 16px;
        }
        .result-glow {
            position: absolute;
            top: -60px;
            right: -40px;
            width: 220px;
            height: 220px;
            border-radius: 50%;
            filter: blur(10px);
            opacity: 0.22;
            pointer-events: none;
        }
        .result-head {
            position: relative;
            display: flex;
            align-items: center;
            gap: 14px;
        }
        .result-icon {
            width: 58px;
            height: 58px;
            flex: 0 0 58px;
            display: grid;
            place-items: center;
            font-size: 28px;
            border-radius: 17px;
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid rgba(148, 163, 184, 0.18);
        }
        .result-kicker {
            font-size: 0.64rem;
            letter-spacing: 0.18em;
            text-transform: uppercase;
            color: var(--muted);
            font-weight: 600;
        }
        .result-title {
            font-family: 'Segoe UI Semibold', 'Segoe UI', system-ui, sans-serif;
            font-size: 1.75rem;
            font-weight: 600;
            color: #f8fafc;
            text-transform: capitalize;
            line-height: 1.15;
            margin-top: 2px;
        }
        .conf {
            margin-left: auto;
            text-align: right;
        }
        .conf-num {
            font-family: 'Segoe UI Semibold', 'Segoe UI', system-ui, sans-serif;
            font-size: 1.55rem;
            font-weight: 600;
            color: #ffffff;
            line-height: 1;
        }
        .conf-num span {
            font-size: 0.85rem;
            color: var(--muted);
            margin-left: 1px;
        }
        .conf-lbl {
            font-size: 0.6rem;
            letter-spacing: 0.16em;
            text-transform: uppercase;
            color: var(--muted);
            margin-top: 4px;
        }
        .prob-list {
            position: relative;
            display: flex;
            flex-direction: column;
            gap: 11px;
            margin-top: 20px;
        }
        .prob-row { width: 100%; }
        .prob-head {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            margin-bottom: 5px;
        }
        .prob-name {
            font-size: 0.84rem;
            color: #dbe3f0;
            text-transform: capitalize;
            font-weight: 500;
        }
        .prob-val {
            font-size: 0.76rem;
            color: #9aa8c0;
            font-variant-numeric: tabular-nums;
        }
        .prob-track {
            height: 8px;
            border-radius: 999px;
            background: rgba(148, 163, 184, 0.12);
            overflow: hidden;
        }
        .prob-fill {
            height: 100%;
            border-radius: 999px;
            transition: width 0.5s ease;
        }
        .result-note {
            position: relative;
            margin-top: 18px;
            padding: 12px 14px;
            border-radius: 12px;
            border: 1px solid rgba(148, 163, 184, 0.14);
            background: rgba(255, 255, 255, 0.03);
            font-size: 0.8rem;
            line-height: 1.55;
            color: #b6c1d4;
        }
        .result-foot {
            position: relative;
            margin-top: 14px;
            font-size: 0.7rem;
            letter-spacing: 0.04em;
            color: #7f8da6;
        }

        .empty-card {
            border-radius: 22px;
            border: 1px dashed rgba(148, 163, 184, 0.26);
            background: linear-gradient(160deg, rgba(20, 27, 48, 0.6), rgba(11, 16, 31, 0.55));
            padding: 46px 30px;
            text-align: center;
        }
        .empty-icon {
            font-size: 2.4rem;
            margin-bottom: 8px;
        }
        .empty-title {
            font-family: 'Segoe UI Semibold', 'Segoe UI', system-ui, sans-serif;
            font-size: 1.3rem;
            font-weight: 600;
            color: #e9eefb;
            margin-bottom: 8px;
        }
        .empty-text {
            max-width: 560px;
            margin: 0 auto;
            font-size: 0.87rem;
            line-height: 1.65;
            color: #93a1b8;
        }
        .empty-card .chip-row {
            justify-content: center;
            margin-top: 20px;
        }

        .image-caption {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 8px;
            margin-top: 10px;
        }
        .image-caption .name {
            font-size: 0.82rem;
            color: #cbd5e1;
            font-weight: 500;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
            max-width: 100%;
        }
        .image-caption .meta {
            font-size: 0.68rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #7f8da6;
            padding: 3px 8px;
            border-radius: 999px;
            border: 1px solid rgba(148, 163, 184, 0.16);
        }

        .counters {
            display: flex;
            gap: 8px;
            margin-top: 8px;
        }
        .counters .meta {
            font-size: 0.68rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #7f8da6;
            padding: 4px 9px;
            border-radius: 999px;
            border: 1px solid rgba(148, 163, 184, 0.16);
            background: rgba(255, 255, 255, 0.02);
        }

        .footer {
            margin-top: 42px;
            padding-top: 18px;
            border-top: 1px solid var(--border);
            text-align: center;
            font-size: 0.72rem;
            letter-spacing: 0.04em;
            color: #6f7d95;
        }

        .stButton > button {
            border-radius: 12px;
            border: 1px solid rgba(148, 163, 184, 0.22);
            background: rgba(255, 255, 255, 0.03);
            color: #e2e8f0;
            font-weight: 600;
            transition: all 0.16s ease;
        }
        .stButton > button:hover {
            border-color: rgba(139, 92, 246, 0.6);
            background: rgba(139, 92, 246, 0.12);
            color: #ffffff;
            transform: translateY(-1px);
        }
        .stButton > button[kind="primary"],
        [data-testid="stBaseButton-primary"] {
            background: linear-gradient(135deg, #8b5cf6, #ec4899);
            border: none;
            color: #ffffff;
            box-shadow: 0 16px 34px -16px rgba(139, 92, 246, 0.95);
        }
        .stButton > button[kind="primary"]:hover,
        [data-testid="stBaseButton-primary"]:hover {
            box-shadow: 0 20px 40px -16px rgba(236, 72, 153, 0.8);
            transform: translateY(-1px);
        }

        [data-testid="stFileUploaderDropzone"] {
            background: rgba(255, 255, 255, 0.02);
            border: 1px dashed rgba(139, 92, 246, 0.42);
            border-radius: 16px;
            padding: 10px;
        }
        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: rgba(139, 92, 246, 0.7);
            background: rgba(139, 92, 246, 0.05);
        }

        .stTextArea textarea {
            background: rgba(8, 11, 22, 0.7) !important;
            border: 1px solid rgba(148, 163, 184, 0.18) !important;
            border-radius: 14px !important;
            color: var(--text) !important;
            font-size: 0.92rem !important;
            line-height: 1.6 !important;
        }
        .stTextArea textarea:focus {
            border-color: rgba(139, 92, 246, 0.65) !important;
            box-shadow: 0 0 0 3px rgba(139, 92, 246, 0.14) !important;
        }

        [data-testid="stButtonGroup"] > div[role="radiogroup"] { gap: 6px; }
        [data-testid="stButtonGroup"] button {
            border-radius: 10px !important;
            border: 1px solid rgba(148, 163, 184, 0.18) !important;
            background: rgba(255, 255, 255, 0.02) !important;
            color: #b9c4d6 !important;
            font-weight: 600 !important;
            padding: 7px 14px !important;
        }
        [data-testid="stButtonGroup"] button:hover {
            border-color: rgba(139, 92, 246, 0.5) !important;
            background: rgba(139, 92, 246, 0.1) !important;
        }
        [data-testid="stButtonGroup"] button[aria-checked="true"] {
            background: linear-gradient(135deg, rgba(139, 92, 246, 0.34), rgba(34, 211, 238, 0.16)) !important;
            border-color: rgba(139, 92, 246, 0.6) !important;
            color: #ffffff !important;
        }

        [data-testid="stImage"] img {
            border-radius: 14px;
        }

        div[data-testid="stExpander"] {
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 14px;
            background: rgba(255, 255, 255, 0.02);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(eyebrow: str, title: str, accent: str, subtitle: str, chips: list[str]):
    chip_html = "".join(
        f'<span class="chip{" accent" if index == 0 else ""}">{html.escape(chip)}</span>'
        for index, chip in enumerate(chips)
    )
    _render_html(
        f"""
        <div class="hero">
            <div class="hero-eyebrow">{html.escape(eyebrow)}</div>
            <div class="hero-title">{html.escape(title)} <span>{html.escape(accent)}</span></div>
            <p class="hero-sub">{html.escape(subtitle)}</p>
            <div class="chip-row">{chip_html}</div>
        </div>
        """,
    )


def render_empty_state(icon: str, title: str, text: str, chips: list[str]):
    chip_html = "".join(f'<span class="chip">{html.escape(chip)}</span>' for chip in chips)
    _render_html(
        f"""
        <div class="empty-card">
            <div class="empty-icon">{icon}</div>
            <div class="empty-title">{html.escape(title)}</div>
            <div class="empty-text">{html.escape(text)}</div>
            <div class="chip-row">{chip_html}</div>
        </div>
        """,
    )


def render_probability_rows(probabilities: dict) -> str:
    items = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
    rows = []
    for name, value in items:
        style = FLOWER_STYLE.get(str(name)) or TEXT_STYLE.get(str(name)) or {"color": "#8b5cf6"}
        color = style["color"]
        percentage = float(value) * 100
        label = html.escape(str(name))
        rows.append(
            f"""
            <div class="prob-row">
                <div class="prob-head">
                    <span class="prob-name">{label}</span>
                    <span class="prob-val">{percentage:.1f}%</span>
                </div>
                <div class="prob-track">
                    <div class="prob-fill" style="width:{percentage:.2f}%;background:linear-gradient(90deg,{color}99,{color})"></div>
                </div>
            </div>
            """
        )
    return "".join(rows)


def render_result_card(
    label: str,
    probabilities: dict | None,
    kicker: str,
    note: str | None = None,
    footer: str | None = None,
):
    style = FLOWER_STYLE.get(str(label)) or TEXT_STYLE.get(str(label)) or {
        "icon": "✦",
        "color": "#8b5cf6",
    }
    icon = style["icon"]
    accent = style["color"]
    confidence_html = ""
    if probabilities:
        best = max(float(value) for value in probabilities.values()) * 100
        confidence_html = f"""
            <div class="conf">
                <div class="conf-num">{best:.1f}<span>%</span></div>
                <div class="conf-lbl">confidence</div>
            </div>
        """
    bars = (
        f'<div class="prob-list">{render_probability_rows(probabilities)}</div>'
        if probabilities
        else ""
    )
    note_html = f'<div class="result-note">{html.escape(note)}</div>' if note else ""
    footer_html = f'<div class="result-foot">{html.escape(footer)}</div>' if footer else ""
    _render_html(
        f"""
        <div class="result-card">
            <div class="result-glow" style="background:{accent}"></div>
            <div class="result-head">
                <div class="result-icon" style="border-color:{accent}55;background:{accent}18">{icon}</div>
                <div>
                    <div class="result-kicker">{html.escape(kicker)}</div>
                    <div class="result-title">{html.escape(str(label))}</div>
                </div>
                {confidence_html}
            </div>
            {bars}
            {note_html}
            {footer_html}
        </div>
        """,
    )


@st.cache_resource(show_spinner="Loading model...")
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


def image_page():
    render_hero(
        "PART B · IMAGE CLASSIFICATION",
        "Flower",
        "Recognition",
        "Pick a sample or upload your own photo. The saved models turn every image into HOG and color-histogram features, then predict one of five flower classes.",
        ["5 classes", "HOG + color histogram", "8,196 features", "3 models"],
    )

    if not IMAGE_MODELS_DIR.exists():
        st.error(f"Image models directory not found: {IMAGE_MODELS_DIR}")
        return

    source = st.segmented_control(
        "Image source",
        ["Upload image", "Sample gallery"],
        default="Upload image",
        label_visibility="collapsed",
    )

    image_bytes = None
    image_name = None
    image_tag = None

    if source == "Sample gallery":
        samples = load_sample_images()
        if not samples:
            st.info("No sample images found in the dataset folder.")
        else:
            _render_html('<div class="field-label">Pick a sample image</div>')
            columns = st.columns(len(samples))
            for column, (class_name, _file_name, _data, thumbnail) in zip(columns, samples):
                with column:
                    st.image(thumbnail, use_container_width=True)
                    if st.button(
                        class_name.title(),
                        key=f"sample_{class_name}",
                        use_container_width=True,
                        type=(
                            "primary"
                            if class_name == st.session_state.get("sample_class")
                            else "secondary"
                        ),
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
            "Drop a flower photo here",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            label_visibility="collapsed",
        )
        if uploaded is not None:
            image_bytes = uploaded.getvalue()
            image_name = uploaded.name
            image_tag = "Uploaded image"

    if image_bytes is None:
        render_empty_state(
            "🖼️",
            "Nothing selected yet",
            "Upload a flower photo or switch to the sample gallery to try the models instantly.",
            ["daisy", "dandelion", "rose", "sunflower", "tulip"],
        )
        return

    try:
        with Image.open(io.BytesIO(image_bytes)) as preview:
            width, height = preview.size
    except Exception:
        width, height = 0, 0

    st.write("")
    left, right = st.columns([0.95, 1.05], gap="large")

    with left:
        with st.container(border=True):
            st.image(image_bytes, use_container_width=True)
            _render_html(
                f"""
                <div class="image-caption">
                    <span class="name">{html.escape(image_name or "image")}</span>
                    <span class="meta">{image_tag or "image"}</span>
                    <span class="meta">{width}×{height}px</span>
                </div>
                """,
            )

    with right:
        _render_html('<div class="field-label">Choose a model</div>')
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
                    f"K-Means placed this image in cluster {result['cluster']}, which maps "
                    f"to {str(result['label']).title()} using the majority training label."
                )
            render_result_card(
                result["label"],
                result.get("probabilities"),
                "Prediction",
                note=note,
                footer=f"Model · {result.get('model')}",
            )
        else:
            _render_html(
                '<div class="result-note" style="margin-top:16px">Choose a model and press '
                "<b>Classify image</b> to see the prediction, confidence, and class probabilities.</div>",
            )


def text_page():
    render_hero(
        "PART C · TEXT CLASSIFICATION",
        "SMS Spam",
        "Detection",
        "Paste an SMS message or load an example. The saved TF-IDF + Logistic Regression pipeline labels it as spam or ham and shows the probability of each class.",
        ["2 classes", "TF-IDF bigrams", "Logistic Regression", "97.9% test accuracy"],
    )

    if not TEXT_MODEL_PATH.exists():
        st.error(f"Text model not found: {TEXT_MODEL_PATH}")
        return

    if "sms_text" not in st.session_state:
        st.session_state.sms_text = ""

    left, right = st.columns([1.05, 0.95], gap="large")

    with left:
        _render_html('<div class="field-label">Quick examples</div>')
        example_columns = st.columns(2)
        if example_columns[0].button("Try a spam message", use_container_width=True):
            st.session_state.sms_text = SPAM_EXAMPLE
        if example_columns[1].button("Try a normal message", use_container_width=True):
            st.session_state.sms_text = HAM_EXAMPLE

        text = st.text_area(
            "Message",
            key="sms_text",
            height=170,
            placeholder="Type or paste an SMS message...",
        )
        words = len(text.split())
        characters = len(text)
        _render_html(
            f"""
            <div class="counters">
                <span class="meta">{words} words</span>
                <span class="meta">{characters} characters</span>
            </div>
            """,
        )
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
            render_result_card(
                result["label"],
                result.get("probabilities"),
                "Prediction",
                footer="Model · TF-IDF + Logistic Regression",
            )
        else:
            render_empty_state(
                "💬",
                "Ready when you are",
                "Type a message or pick an example on the left, then press Classify message.",
                ["ham", "spam"],
            )


def numerical_page():
    render_hero(
        "PART A · NUMERICAL REGRESSION",
        "Car Price",
        "Prediction",
        "This tab will collect car features and return a predicted price using saved Linear Regression and KNN Regressor models. The models are not in the repository yet.",
        ["Linear Regression", "KNN Regressor", "MAE · RMSE · R²", "Coming soon"],
    )

    render_empty_state(
        "📈",
        "Regression models are not saved yet",
        "Part A currently has preprocessing and EDA only. Once a trained regression pipeline is saved, this tab will load it and predict prices without retraining anything.",
        ["Encode categoricals", "Scale features", "Predict price"],
    )




def main():
    st.set_page_config(
        page_title="ML Studio · Flowers & SMS",
        page_icon="✦",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_css()

    with st.sidebar:
        _render_html(
            """
            <div class="brand">
                <div class="brand-mark">✦</div>
                <div>
                    <div class="brand-title">ML Studio</div>
                    <div class="brand-sub">Machine Learning Project</div>
                </div>
            </div>
            """,
        )
        selection = st.radio("Navigate", list(PAGES), label_visibility="collapsed")
        _render_html('<div class="side-label">Model status</div>')
        _render_html(
            """
            <div class="status-row"><span class="dot ready"></span> Image models loaded</div>
            <div class="status-row"><span class="dot ready"></span> Text pipeline loaded</div>
            <div class="status-row"><span class="dot pending"></span> Regression pending</div>
            """,
        )
        _render_html(
            '<div class="side-foot">Models are loaded from disk at prediction time. Nothing is retrained inside this app.</div>'
        )

    page = PAGES[selection]
    if page == "image":
        image_page()
    elif page == "text":
        text_page()
    else:
        numerical_page()

    _render_html(
        '<div class="footer">Built with Streamlit · Saved models only · No retraining</div>'
    )


main()
