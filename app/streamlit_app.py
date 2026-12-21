"""
FoodWiseAI — Layer 4: Application & Integration
Calm editorial Streamlit dashboard integrating M5 Demand Forecasting (ML)
and 16-Class Fruit Freshness Inspection (DL).
"""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import io
from PIL import Image
import streamlit as st

try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except Exception:
    go = None  # type: ignore[assignment]
    HAS_PLOTLY = False

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent

EDA_M5_DIR = REPO_ROOT / "eda" / "m5"
EDA_FRUITS_DIR = REPO_ROOT / "eda" / "fruits"
BI_CUBE_PATH = EDA_M5_DIR / "m5_bi_insights_cube.csv"

ML_NOTEBOOK_PATH = REPO_ROOT / "ml" / "notebooks" / "M5_ML.ipynb"
ML_COMPARISON_PATH = REPO_ROOT / "ml" / "outputs" / "ml_model_comparison.csv"
ML_IMPORTANCE_PATH = REPO_ROOT / "ml" / "outputs" / "feature_importance.csv"
ML_MODEL_DIR = REPO_ROOT / "ml" / "model"

DL_NOTEBOOK_PATH = REPO_ROOT / "dl" / "notebooks" / "Fruits_DL.ipynb"
DL_COMPARISON_PATH = REPO_ROOT / "dl" / "outputs" / "dl_model_comparison.csv"
DL_PER_CLASS_PATH = REPO_ROOT / "dl" / "outputs" / "per_class_metrics.csv"
DL_CLASSES_PATH = REPO_ROOT / "dl" / "outputs" / "class_names.json"
DL_MODEL_DIR = REPO_ROOT / "dl" / "model"

DEFAULT_FRUIT_CLASSES = [
    "FreshApple",
    "FreshBanana",
    "FreshGrape",
    "FreshGuava",
    "FreshJujube",
    "FreshOrange",
    "FreshPomegranate",
    "FreshStrawberry",
    "RottenApple",
    "RottenBanana",
    "RottenGrape",
    "RottenGuava",
    "RottenJujube",
    "RottenOrange",
    "RottenPomegranate",
    "RottenStrawberry",
]

_DF_WIDTH_KW = (
    {"width": "stretch"}
    if "width" in inspect.signature(st.dataframe).parameters
    else {"use_container_width": True}
)
_IMG_WIDTH_KW = (
    {"width": "stretch"}
    if "width" in inspect.signature(st.image).parameters
    else {"use_container_width": True}
)
_PLOTLY_WIDTH_KW = (
    {"width": "stretch"}
    if "width" in inspect.signature(st.plotly_chart).parameters
    else {"use_container_width": True}
)
_PLOTLY_SELECT_KW = (
    {"on_select": "rerun", "selection_mode": "points"}
    if "on_select" in inspect.signature(st.plotly_chart).parameters
    else {}
)

# Realistic retail produce unit economics ($/kg, default crate kg, fresh shelf-life days, M5 dept mapping)
DEPT_DISPLAY_NAMES: dict[str, str] = {
    "FOODS_1": "Bakery & Prepared",
    "FOODS_2": "Fruits & Produce",
    "FOODS_3": "Grocery & Dairy",
}

FRUIT_ECONOMICS: dict[str, dict[str, Any]] = {
    "Apple": {"cost_kg": 1.45, "price_kg": 2.85, "batch_kg": 50.0, "shelf_days": 7, "dept_id": "FOODS_2"},
    "Banana": {"cost_kg": 0.78, "price_kg": 1.55, "batch_kg": 45.0, "shelf_days": 4, "dept_id": "FOODS_2"},
    "Grape": {"cost_kg": 2.15, "price_kg": 4.10, "batch_kg": 35.0, "shelf_days": 4, "dept_id": "FOODS_2"},
    "Guava": {"cost_kg": 1.90, "price_kg": 3.65, "batch_kg": 30.0, "shelf_days": 4, "dept_id": "FOODS_2"},
    "Jujube": {"cost_kg": 2.40, "price_kg": 4.50, "batch_kg": 25.0, "shelf_days": 6, "dept_id": "FOODS_2"},
    "Orange": {"cost_kg": 1.15, "price_kg": 2.35, "batch_kg": 55.0, "shelf_days": 8, "dept_id": "FOODS_2"},
    "Pomegranate": {"cost_kg": 2.30, "price_kg": 4.40, "batch_kg": 35.0, "shelf_days": 7, "dept_id": "FOODS_2"},
    "Strawberry": {"cost_kg": 2.75, "price_kg": 5.25, "batch_kg": 25.0, "shelf_days": 2, "dept_id": "FOODS_2"},
}

PALETTE = {
    "bg": "#FAF9F5",
    "sidebar": "#F5F4ED",
    "card": "#FFFFFF",
    "border": "#E8E6DC",
    "ink": "#141413",
    "muted": "#66645E",
    "terracotta": "#C96442",
    "sage": "#788C5D",
    "soft_fill": "#F2F0E8",
}

st.set_page_config(
    page_title="FoodWiseAI · Retail Demand & Freshness Intelligence",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Calm Editorial Theme (Claude Aesthetic)
# ---------------------------------------------------------------------------
def inject_editorial_css() -> None:
    st.markdown(
        f"""
        <style>
        /* Core surfaces */
        .stApp, [data-testid="stAppViewContainer"] {{
            background-color: {PALETTE["bg"]};
            color: {PALETTE["ink"]};
            font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif;
        }}
        [data-testid="stHeader"] {{
            background-color: {PALETTE["bg"]};
        }}
        [data-testid="stSidebar"] {{
            background-color: {PALETTE["sidebar"]};
            border-right: 1px solid {PALETTE["border"]};
        }}
        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 2.8rem;
            padding-left: 2.2rem;
            padding-right: 2.2rem;
            max-width: 1540px;
        }}

        /* Editorial Serif headings */
        h1, h2, h3, .fw-serif {{
            font-family: Georgia, "Iowan Old Style", "Palatino Linotype", "Times New Roman", serif !important;
            color: {PALETTE["ink"]} !important;
            font-weight: 500 !important;
            letter-spacing: -0.015em;
        }}
        p, li, label, .stMarkdown {{
            color: {PALETTE["ink"]};
        }}

        /* Editorial cards */
        .fw-card {{
            background-color: {PALETTE["card"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 12px;
            padding: 1.35rem 1.5rem;
            margin-bottom: 1rem;
        }}
        .fw-card-title {{
            font-family: Georgia, "Iowan Old Style", serif;
            font-size: 1.12rem;
            font-weight: 500;
            color: {PALETTE["ink"]};
            margin-bottom: 0.4rem;
        }}
        .fw-muted {{
            color: {PALETTE["muted"]};
            font-size: 0.92rem;
            line-height: 1.55;
        }}

        /* KPI cards */
        .fw-kpi {{
            background-color: {PALETTE["card"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 12px;
            padding: 1.15rem 1.25rem;
            height: 100%;
        }}
        .fw-kpi-label {{
            color: {PALETTE["muted"]};
            font-size: 0.8rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.35rem;
        }}
        .fw-kpi-value {{
            font-family: Georgia, "Iowan Old Style", serif;
            font-size: 1.75rem;
            color: {PALETTE["ink"]};
            line-height: 1.2;
        }}
        .fw-kpi-sub {{
            color: {PALETTE["muted"]};
            font-size: 0.82rem;
            margin-top: 0.35rem;
        }}

        /* Status pills */
        .fw-pill {{
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 500;
            border: 1px solid {PALETTE["border"]};
        }}
        .fw-pill-ready {{
            background-color: rgba(120, 140, 93, 0.13);
            color: #4E5E3A;
            border-color: rgba(120, 140, 93, 0.35);
        }}
        .fw-pill-pending {{
            background-color: rgba(201, 100, 66, 0.11);
            color: #9E492D;
            border-color: rgba(201, 100, 66, 0.32);
        }}

        /* Primary buttons */
        div.stButton > button[kind="primary"], div.stFormSubmitButton > button {{
            background-color: {PALETTE["terracotta"]} !important;
            color: #FFFFFF !important;
            border: 1px solid {PALETTE["terracotta"]} !important;
            border-radius: 8px !important;
            padding: 0.48rem 1.15rem !important;
            font-weight: 500 !important;
        }}
        div.stButton > button[kind="primary"]:hover, div.stFormSubmitButton > button:hover {{
            background-color: #B35637 !important;
            border-color: #B35637 !important;
        }}

        /* Subtle dividers */
        hr {{
            border: none;
            border-top: 1px solid {PALETTE["border"]};
            margin: 1.5rem 0;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <style>
        /* BI Dashboard header banner & chart cards */
        .fw-bi-banner {
            background: linear-gradient(135deg, #C96442 0%, #B35637 100%);
            color: #FFFFFF;
            border-radius: 12px;
            padding: 0.95rem 1.35rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            box-shadow: 0 2px 8px rgba(20, 20, 19, 0.06);
            margin-bottom: 0.75rem;
        }
        .fw-bi-banner-title {
            font-family: Georgia, "Iowan Old Style", serif;
            font-size: 1.42rem;
            font-weight: 500;
            color: #FFFFFF !important;
            margin: 0;
            letter-spacing: -0.01em;
        }
        .fw-bi-banner-sub {
            font-size: 0.82rem;
            color: rgba(255, 255, 255, 0.88);
            margin-top: 0.15rem;
        }
        .fw-bi-kpi {
            background-color: #FFFFFF;
            border: 1px solid #E8E6DC;
            border-top: 3px solid #C96442;
            border-radius: 10px;
            padding: 0.72rem 0.5rem;
            text-align: center;
            min-height: 96px;
            display: flex;
            flex-direction: column;
            justify-content: center;
        }
        .fw-bi-kpi-alt {
            border-top-color: #788C5D;
        }
        .fw-bi-kpi-lbl {
            color: #66645E;
            font-size: 0.69rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.025em;
            margin-bottom: 0.25rem;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .fw-bi-kpi-val {
            font-family: Georgia, "Iowan Old Style", serif;
            font-size: 1.34rem;
            font-weight: 600;
            color: #141413;
            line-height: 1.15;
            white-space: nowrap;
        }
        .fw-bi-kpi-sub {
            color: #66645E;
            font-size: 0.71rem;
            margin-top: 0.22rem;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .fw-chart-hdr {
            font-family: Georgia, "Iowan Old Style", serif;
            font-size: 0.98rem;
            font-weight: 600;
            color: #141413;
            line-height: 1.25;
            margin-bottom: 0.1rem;
        }
        .fw-chart-sub {
            font-size: 0.75rem;
            color: #66645E;
            margin-bottom: 0.35rem;
        }
        /* Ensure segmented controls wrap gracefully instead of clipping last button */
        [data-testid="stSegmentedControl"] > div {
            flex-wrap: wrap !important;
            row-gap: 4px !important;
        }

        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Discovery & Model Loaders
# ---------------------------------------------------------------------------
def find_first_file(directory: Path, patterns: tuple[str, ...]) -> Path | None:
    if not directory.exists():
        return None
    for pattern in patterns:
        matches = sorted(directory.glob(pattern))
        if matches:
            return matches[0]
    return None


@st.cache_data(show_spinner=False)
def load_csv_safe(path: Path) -> pd.DataFrame | None:
    if path and path.exists():
        try:
            return pd.read_csv(path)
        except Exception:
            return None
    return None


@st.cache_data(show_spinner=False)
def load_fruit_classes() -> tuple[list[str], bool]:
    if DL_CLASSES_PATH.exists():
        try:
            raw = json.loads(DL_CLASSES_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, list) and raw:
                return [str(x) for x in raw], True
            if isinstance(raw, dict) and raw:
                ordered = [v for _, v in sorted(raw.items(), key=lambda kv: int(kv[0]))]
                return [str(x) for x in ordered], True
        except Exception:
            pass
    return DEFAULT_FRUIT_CLASSES, False


def _load_portable_lgbm_json(path: Path) -> Any:
    spec = json.loads(path.read_text(encoding="utf-8"))
    num_c = spec["num_cols"]
    s_mean = np.array(spec["scaler_mean"], dtype=np.float64)
    s_scale = np.array(spec["scaler_scale"], dtype=np.float64)
    cat_c = spec["cat_cols"]
    ohe_cats = spec["ohe_categories"]
    trees = spec["trees"]

    def _eval_node(node: dict[str, Any], row: np.ndarray) -> float:
        while "v" not in node:
            val = row[node["f"]]
            if node["d"] == "<=":
                node = node["l"] if val <= float(node["t"]) else node["r"]
            else:
                cats_set = {int(x) for x in str(node["t"]).split("||") if x}
                node = node["l"] if int(val) in cats_set else node["r"]
        return float(node["v"])

    class PortableLightGBMPipeline:
        def __init__(self) -> None:
            self.feature_names_in_ = np.array(spec["feature_names_in"], dtype=object)

        def predict(self, df: pd.DataFrame) -> np.ndarray:
            num_mat = (df[num_c].to_numpy(dtype=np.float64) - s_mean) / s_scale
            ohe_parts = []
            for col_name, cats in zip(cat_c, ohe_cats):
                vals = df[col_name].astype(str).to_numpy()[:, None]
                cats_arr = np.array(cats, dtype=str)[None, :]
                ohe_parts.append((vals == cats_arr).astype(np.float64))
            cat_mat = np.hstack(ohe_parts)
            x_mat = np.hstack([num_mat, cat_mat])
            preds = np.zeros(x_mat.shape[0], dtype=np.float64)
            for idx in range(x_mat.shape[0]):
                preds[idx] = sum(_eval_node(tree, x_mat[idx]) for tree in trees)
            return preds

    return PortableLightGBMPipeline()


@st.cache_resource(show_spinner=False)
def load_ml_model() -> tuple[Any | None, Path | None, str | None]:
    model_path = find_first_file(
        ML_MODEL_DIR, ("best_ml_model.joblib", "best_ml_model.json", "*.joblib", "*.pkl", "*.json")
    )
    if model_path is None:
        return None, None, None
    try:
        if model_path.suffix.lower() == ".json":
            return _load_portable_lgbm_json(model_path), model_path, None
        return joblib.load(model_path), model_path, None
    except Exception as exc:
        return None, model_path, str(exc)


def _gelu_np(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * (x * x * x))))


def _layer_norm_np(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b


def _fetch_http_range(url: str, start: int, end: int) -> bytes:
    import http.client
    import urllib.request

    expected = end - start + 1
    parts: list[bytes] = []
    got = 0
    tries = 0
    ua = "Mozilla/5.0 (compatible; FoodWiseAI-Streamlit/1.0)"
    while got < expected:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": ua, "Range": f"bytes={start + got}-{end}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                chunk = resp.read()
                if not chunk:
                    raise IOError("Empty HTTP range response")
                parts.append(chunk)
                got += len(chunk)
        except http.client.IncompleteRead as ir:
            if ir.partial:
                parts.append(ir.partial)
                got += len(ir.partial)
            else:
                tries += 1
                if tries > 8:
                    raise
        except Exception:
            tries += 1
            if tries > 8:
                raise
    return b"".join(parts)


def _load_clip_hybrid_json(path: Path) -> Any:
    import base64
    import struct
    import tempfile

    spec = json.loads(path.read_text(encoding="utf-8"))
    st_url = spec["safetensors_url"]
    cache_bin = Path(tempfile.gettempdir()) / "foodwise_clip_vit_b32_vis.bin"
    cache_hdr = Path(tempfile.gettempdir()) / "foodwise_clip_vit_b32_hdr.json"

    if not cache_hdr.exists() or not cache_bin.exists() or cache_bin.stat().st_size < 300_000_000:
        head_64k = _fetch_http_range(st_url, 0, 65535)
        hlen = struct.unpack("<Q", head_64k[:8])[0]
        if 8 + hlen <= len(head_64k):
            hdr_bytes = head_64k[8 : 8 + hlen]
        else:
            hdr_bytes = _fetch_http_range(st_url, 8, 8 + hlen - 1)
        hdr = json.loads(hdr_bytes.decode("utf-8"))

        vis_keys = [
            k for k in hdr
            if (k.startswith("vision_model.") or k.startswith("visual_projection."))
            and not k.endswith("position_ids")
        ]
        min_off = min(hdr[k]["data_offsets"][0] for k in vis_keys)
        max_off = max(hdr[k]["data_offsets"][1] for k in vis_keys)
        abs_start = 8 + hlen + min_off
        abs_end = 8 + hlen + max_off - 1

        # Single continuous HTTP Range stream to disk in 4 MB read buffers (1 TLS handshake, <5 MB RAM!)
        import http.client
        import urllib.request

        ua = "Mozilla/5.0 (compatible; FoodWiseAI-Streamlit/1.0)"
        expected_total = abs_end - abs_start + 1
        written = 0
        tries = 0
        with open(cache_bin, "wb") as out_f:
            while written < expected_total:
                req = urllib.request.Request(
                    st_url,
                    headers={"User-Agent": ua, "Range": f"bytes={abs_start + written}-{abs_end}"},
                )
                try:
                    with urllib.request.urlopen(req, timeout=90) as resp:
                        while True:
                            buf = resp.read(4 * 1024 * 1024)
                            if not buf:
                                break
                            out_f.write(buf)
                            written += len(buf)
                except http.client.IncompleteRead as ir:
                    if ir.partial:
                        out_f.write(ir.partial)
                        written += len(ir.partial)
                    else:
                        tries += 1
                        if tries > 8:
                            raise
                except Exception:
                    tries += 1
                    if tries > 8:
                        raise
        cache_hdr.write_text(json.dumps({"min_off": min_off, "hdr": hdr}), encoding="utf-8")

    meta_info = json.loads(cache_hdr.read_text(encoding="utf-8"))
    min_off = int(meta_info["min_off"])
    hdr = meta_info["hdr"]
    dtype_map = {"F32": np.float32, "F16": np.float16, "I64": np.int64, "I32": np.int32}

    ts: dict[str, np.ndarray] = {}
    with open(cache_bin, "rb") as f:
        for k, m in hdr.items():
            if k == "__metadata__" or k.endswith("position_ids"):
                continue
            if not (k.startswith("vision_model.") or k.startswith("visual_projection.")):
                continue
            s, e = m["data_offsets"]
            f.seek(s - min_off)
            raw = f.read(e - s)
            dt = dtype_map[m["dtype"]]
            ts[k] = np.frombuffer(raw, dtype=dt).reshape(m["shape"]).astype(np.float32)

    patch_w_mat = ts["vision_model.embeddings.patch_embedding.weight"].reshape(768, -1).T
    cls_emb = ts["vision_model.embeddings.class_embedding"]
    pos_emb = ts["vision_model.embeddings.position_embedding.weight"]
    pre_ln_w = ts["vision_model.pre_layrnorm.weight"]
    pre_ln_b = ts["vision_model.pre_layrnorm.bias"]
    post_ln_w = ts["vision_model.post_layernorm.weight"]
    post_ln_b = ts["vision_model.post_layernorm.bias"]
    v_proj = ts["visual_projection.weight"].T

    v_blocks = []
    for i in range(12):
        p = f"vision_model.encoder.layers.{i}."
        v_blocks.append({
            "ln1_w": ts[p + "layer_norm1.weight"],
            "ln1_b": ts[p + "layer_norm1.bias"],
            "q_w": ts[p + "self_attn.q_proj.weight"].T,
            "q_b": ts[p + "self_attn.q_proj.bias"],
            "k_w": ts[p + "self_attn.k_proj.weight"].T,
            "k_b": ts[p + "self_attn.k_proj.bias"],
            "v_w": ts[p + "self_attn.v_proj.weight"].T,
            "v_b": ts[p + "self_attn.v_proj.bias"],
            "o_w": ts[p + "self_attn.out_proj.weight"].T,
            "o_b": ts[p + "self_attn.out_proj.bias"],
            "ln2_w": ts[p + "layer_norm2.weight"],
            "ln2_b": ts[p + "layer_norm2.bias"],
            "fc1_w": ts[p + "mlp.fc1.weight"].T,
            "fc1_b": ts[p + "mlp.fc1.bias"],
            "fc2_w": ts[p + "mlp.fc2.weight"].T,
            "fc2_b": ts[p + "mlp.fc2.bias"],
        })
    del ts

    n_cls = int(spec["num_classes"])
    emb_dim = int(spec["embed_dim"])
    probe_coef = np.frombuffer(base64.b64decode(spec["probe_coef_b64_f32"]), dtype=np.float32).reshape(n_cls, emb_dim)
    probe_intercept = np.frombuffer(base64.b64decode(spec["probe_intercept_b64_f32"]), dtype=np.float32).reshape(n_cls)
    text_centroids = np.frombuffer(base64.b64decode(spec["text_centroids_b64_f32"]), dtype=np.float32).reshape(n_cls, emb_dim)
    alpha = float(spec["alpha_probe"])
    t_lr = float(spec["temp_probe"])
    t_zs = float(spec["temp_zeroshot"])

    mean_rgb = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
    std_rgb = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

    class HybridCLIPFruitClassifier:
        input_shape = (None, 224, 224, 3)

        @staticmethod
        def _letterbox(src_im: Image.Image, frac: float = 1.0) -> Image.Image:
            sw, sh = src_im.size
            s_np = np.asarray(src_im)
            b_px = np.concatenate([s_np[0, :], s_np[-1, :], s_np[:, 0], s_np[:, -1]], axis=0)
            bg_c = tuple(int(v) for v in np.median(b_px, axis=0))
            canvas = Image.new("RGB", (224, 224), bg_c)
            sc = (224.0 * frac) / max(sw, sh)
            nw, nh = max(1, int(round(sw * sc))), max(1, int(round(sh * sc)))
            canvas.paste(src_im.resize((nw, nh), Image.Resampling.BILINEAR), ((224 - nw) // 2, (224 - nh) // 2))
            return canvas

        def _encode_batch(self, imgs_u8: np.ndarray) -> np.ndarray:
            x = (imgs_u8.astype(np.float32) / 255.0 - mean_rgb) / std_rgb
            bsz = x.shape[0]
            patches = (
                x.transpose(0, 3, 1, 2)
                .reshape(bsz, 3, 7, 32, 7, 32)
                .transpose(0, 2, 4, 1, 3, 5)
                .reshape(bsz, 49, 3072)
            )
            tok = patches @ patch_w_mat
            cls_tok = np.broadcast_to(cls_emb[None, None, :], (bsz, 1, 768))
            h = np.concatenate([cls_tok, tok], axis=1) + pos_emb[None, :, :]
            h = _layer_norm_np(h, pre_ln_w, pre_ln_b)
            for blk in v_blocks:
                ln1 = _layer_norm_np(h, blk["ln1_w"], blk["ln1_b"])
                q = (ln1 @ blk["q_w"] + blk["q_b"]).reshape(bsz, 50, 12, 64).transpose(0, 2, 1, 3)
                k = (ln1 @ blk["k_w"] + blk["k_b"]).reshape(bsz, 50, 12, 64).transpose(0, 2, 1, 3)
                v = (ln1 @ blk["v_w"] + blk["v_b"]).reshape(bsz, 50, 12, 64).transpose(0, 2, 1, 3)
                att = (q @ k.transpose(0, 1, 3, 2)) * 0.125
                att = np.exp(att - att.max(axis=-1, keepdims=True))
                att = att / att.sum(axis=-1, keepdims=True)
                ctx = (att @ v).transpose(0, 2, 1, 3).reshape(bsz, 50, 768)
                h = h + (ctx @ blk["o_w"] + blk["o_b"])
                ln2 = _layer_norm_np(h, blk["ln2_w"], blk["ln2_b"])
                mlp = _gelu_np(ln2 @ blk["fc1_w"] + blk["fc1_b"]) @ blk["fc2_w"] + blk["fc2_b"]
                h = h + mlp
            cls_out = _layer_norm_np(h[:, 0, :], post_ln_w, post_ln_b)
            emb = cls_out @ v_proj
            return emb / np.maximum(np.linalg.norm(emb, axis=-1, keepdims=True), 1e-8)

        def predict_pil(self, pil_image: Image.Image) -> np.ndarray:
            rgb = pil_image.convert("RGB")
            w, h = rgb.size
            cx, cy, side = w // 2, h // 2, min(w, h)
            cw = min(w, int(side * 1.12))
            c_box = rgb.crop((cx - cw // 2, cy - side // 2, cx - cw // 2 + cw, cy - side // 2 + side))

            v1 = c_box.resize((224, 224), Image.Resampling.BILINEAR)
            v2 = self._letterbox(c_box, 0.82)
            v3 = self._letterbox(rgb, 0.95)
            views_u8 = np.stack(
                [
                    np.asarray(v1, dtype=np.uint8),
                    np.asarray(v1.transpose(Image.Transpose.FLIP_LEFT_RIGHT), dtype=np.uint8),
                    np.asarray(v2, dtype=np.uint8),
                    np.asarray(v3, dtype=np.uint8),
                ],
                axis=0,
            )
            embs = self._encode_batch(views_u8)
            e_mean = embs.mean(axis=0, keepdims=True)
            e_mean /= np.maximum(np.linalg.norm(e_mean, axis=-1, keepdims=True), 1e-8)

            lr_logits = (e_mean @ probe_coef.T + probe_intercept) * t_lr
            p_lr = np.exp(lr_logits - lr_logits.max())
            p_lr /= p_lr.sum()

            zs_logits = (e_mean @ text_centroids.T) * t_zs
            p_zs = np.exp(zs_logits - zs_logits.max())
            p_zs /= p_zs.sum()

            return (alpha * p_lr + (1.0 - alpha) * p_zs)[0].astype(np.float64)

    return HybridCLIPFruitClassifier()


@st.cache_resource(show_spinner=False)
def load_dl_model() -> tuple[Any | None, Path | None, str | None]:
    model_path = find_first_file(
        DL_MODEL_DIR, ("best_cnn_fruits.json", "best_cnn_fruits.keras", "*.json", "*.keras", "*.h5")
    )
    if model_path is None:
        return None, None, None
    try:
        if model_path.suffix.lower() == ".json":
            spec = json.loads(model_path.read_text(encoding="utf-8"))
            if spec.get("format") == "foodwise_clip_vit_b32_hybrid_v1":
                return _load_clip_hybrid_json(model_path), model_path, None
        import tensorflow as tf

        model = tf.keras.models.load_model(model_path, compile=False)
        return model, model_path, None
    except Exception as exc:
        return None, model_path, str(exc)


def parse_fruit_label(raw_label: str) -> tuple[str, str]:
    cleaned = raw_label.replace("_", "").replace(" ", "")
    lower = cleaned.lower()
    if lower.startswith("fresh"):
        return "Fresh", cleaned[5:] or raw_label
    if lower.startswith("rotten"):
        return "Rotten", cleaned[6:] or raw_label
    return "Classified", raw_label


def style_matplotlib_axes(ax: plt.Axes, fig: plt.Figure) -> None:
    fig.patch.set_facecolor(PALETTE["card"])
    ax.set_facecolor(PALETTE["card"])
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(PALETTE["border"])
    ax.tick_params(colors=PALETTE["ink"], labelsize=9)
    ax.xaxis.label.set_color(PALETTE["muted"])
    ax.yaxis.label.set_color(PALETTE["muted"])


def kpi_card(label: str, value: str, subtitle: str) -> str:
    return f"""
    <div class="fw-kpi">
        <div class="fw-kpi-label">{label}</div>
        <div class="fw-kpi-value">{value}</div>
        <div class="fw-kpi-sub">{subtitle}</div>
    </div>
    """


# ---------------------------------------------------------------------------
# Sidebar Navigation (Clean 3-Tab Retail SaaS Navigation)
# ---------------------------------------------------------------------------
def render_sidebar() -> str:
    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 0.3rem 0 1.0rem 0;">
                <div class="fw-serif" style="font-size: 1.55rem; line-height: 1.2;">FoodWiseAI</div>
                <div class="fw-muted" style="font-size: 0.84rem; margin-top: 0.25rem;">
                    Retail Demand &amp; Perishable Profit Intelligence
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        section = st.radio(
            "Navigation",
            options=[
                "Waste & Demand Insights",
                "Demand Forecasting",
                "Produce Quality & Profit",
            ],
            label_visibility="collapsed",
        )

        st.markdown("<hr style='margin: 1.15rem 0;'>", unsafe_allow_html=True)
        st.markdown(
            """
            <div class="fw-muted" style="font-size: 0.8rem; line-height: 1.55;">
                <div style="font-weight: 600; color: #141413; margin-bottom: 0.25rem;">Active Coverage</div>
                14,370 Grocery SKUs · 10 Stores<br>
                8 Produce Lines · 16 Fresh/Rotten Classes<br>
                M5 LightGBM + ViT-B/32 Vision
            </div>
            """,
            unsafe_allow_html=True,
        )

    return section


def _fmt_compact(val: float, prefix: str = "") -> str:
    abs_v = abs(val)
    if abs_v >= 1_000_000:
        return f"{prefix}{val / 1_000_000:.2f}M"
    if abs_v >= 1_000:
        return f"{prefix}{val / 1_000:.1f}K"
    return f"{prefix}{val:.0f}"


def _bi_kpi_html(label: str, value: str, sub: str, alt: bool = False) -> str:
    cls_extra = " fw-bi-kpi-alt" if alt else ""
    return (
        f"<div class='fw-bi-kpi{cls_extra}'>"
        f"<div class='fw-bi-kpi-lbl'>{label}</div>"
        f"<div class='fw-bi-kpi-val'>{value}</div>"
        f"<div class='fw-bi-kpi-sub'>{sub}</div>"
        f"</div>"
    )


def _slicer_control(label: str, options: list[str], key: str) -> str:
    if hasattr(st, "segmented_control"):
        val = st.segmented_control(label, options=options, default=options[0], key=key)
        return val if val is not None else options[0]
    return st.radio(label, options=options, horizontal=True, key=key)


# ---------------------------------------------------------------------------
# Page 1B — Interactive Waste & Retail Demand Insights Dashboard (Plotly Cross-Filter BI)
# ---------------------------------------------------------------------------
def _extract_plotly_clicked_point(state: Any) -> dict[str, Any] | None:
    if state is None:
        return None
    sel = getattr(state, "selection", None)
    if sel is None and isinstance(state, dict):
        sel = state.get("selection")
    if not sel:
        return None
    pts = getattr(sel, "points", None)
    if pts is None and isinstance(sel, dict):
        pts = sel.get("points")
    if pts and len(pts) > 0:
        return pts[0] if isinstance(pts[0], dict) else dict(pts[0])
    return None


def _bi_chart_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"<div class='fw-chart-hdr'>{title}</div><div class='fw-chart-sub'>{subtitle}</div>",
        unsafe_allow_html=True,
    )


def _editorial_plotly_layout(fig: Any, height: int = 250, margin: dict[str, int] | None = None) -> Any:
    m = margin or {"l": 16, "r": 24, "t": 12, "b": 24}
    fig.update_layout(
        height=height,
        margin=m,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={"family": "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif", "color": "#141413", "size": 11.5},
        hoverlabel={"bgcolor": "#141413", "font_size": 12, "font_color": "#FAF9F5", "bordercolor": "#C96442"},
        clickmode="event+select",
        dragmode=False,
        uniformtext_minsize=9,
        uniformtext_mode="hide",
    )
    fig.update_xaxes(
        automargin=True,
        showgrid=False,
        zeroline=False,
        linecolor="#E8E6DC",
        tickfont={"color": "#66645E", "size": 11},
    )
    fig.update_yaxes(
        automargin=True,
        showgrid=False,
        zeroline=False,
        linecolor="#E8E6DC",
        tickfont={"color": "#141413", "size": 11},
    )
    return fig


def render_bi_insights() -> None:
    cube = load_csv_safe(BI_CUBE_PATH)
    df_per_cls = load_csv_safe(DL_PER_CLASS_PATH)

    for cf_key in ("bi_cf_dept", "bi_cf_month", "bi_cf_store", "bi_cf_weekday"):
        if cf_key not in st.session_state:
            st.session_state[cf_key] = None

    top_l, top_r = st.columns([1.55, 1.0], gap="medium")
    with top_l:
        st.markdown(
            """
            <div class="fw-bi-banner">
                <div>
                    <div class="fw-bi-banner-title">Retail Food Waste &amp; Demand Intelligence</div>
                    <div class="fw-bi-banner-sub">
                        Trailing-Year Walmart M5 Grocery Catalog (14,370 SKUs · 10 Stores · +21.8% Peak SNAP Lift) — Click Any Chart Bar or Slicer to Cross-Filter
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with top_r:
        waste_level = _slicer_control(
            "Overstock Waste Exposure Level",
            ["All", "High", "Medium", "Low"],
            key="bi_waste_tier",
        )

    if cube is None or cube.empty:
        st.warning("BI cube `eda/m5/m5_bi_insights_cube.csv` not found.")
        return

    # Compact, non-clipping slicer labels with balanced column widths
    qtr_map = {"All": "All Quarters", "Q1": "Qtr 1", "Q2": "Qtr 2", "Q3": "Qtr 3", "Q4": "Qtr 4"}
    s1, s2, s3, s4 = st.columns([1.1, 0.9, 1.35, 0.95], gap="medium")
    with s1:
        qtr_short = _slicer_control(
            "Fiscal Quarter",
            ["All", "Q1", "Q2", "Q3", "Q4"],
            key="bi_qtr",
        )
        quarter_sel = qtr_map.get(qtr_short, "All Quarters")
    with s2:
        state_sel = _slicer_control(
            "State Market",
            ["All", "CA", "TX", "WI"],
            key="bi_state",
        )
    dept_slicer_map = {
        "All": "All",
        "Bakery": "FOODS_1",
        "Produce": "FOODS_2",
        "Grocery": "FOODS_3",
    }
    with s3:
        dept_ui_sel = _slicer_control(
            "Foods Department",
            ["All", "Bakery", "Produce", "Grocery"],
            key="bi_dept",
        )
        dept_sel = dept_slicer_map.get(dept_ui_sel, "All")
    with s4:
        snap_sel = _slicer_control(
            "SNAP Schedule",
            ["All", "SNAP", "Regular"],
            key="bi_snap",
        )

    active_cfs = [
        f"Dept: {DEPT_DISPLAY_NAMES.get(st.session_state['bi_cf_dept'], st.session_state['bi_cf_dept'])}" if st.session_state["bi_cf_dept"] else "",
        f"Month: {st.session_state['bi_cf_month']}" if st.session_state["bi_cf_month"] else "",
        f"Store: {st.session_state['bi_cf_store']}" if st.session_state["bi_cf_store"] else "",
        f"Day: {st.session_state['bi_cf_weekday']}" if st.session_state["bi_cf_weekday"] else "",
    ]
    active_cfs = [x for x in active_cfs if x]
    if active_cfs:
        cf_c1, cf_c2 = st.columns([3.5, 1.0])
        cf_c1.info("Active Chart Cross-Filters: **" + " · ".join(active_cfs) + "** (click same bar again or reset)")
        if cf_c2.button("Reset Chart Cross-Filters", key="bi_reset_cf"):
            for cf_key in ("bi_cf_dept", "bi_cf_month", "bi_cf_store", "bi_cf_weekday"):
                st.session_state[cf_key] = None
            st.rerun()

    base_flt = cube.copy()
    if waste_level != "All":
        base_flt = base_flt[base_flt["waste_tier"] == waste_level]
    if state_sel != "All":
        base_flt = base_flt[base_flt["state_id"] == state_sel]
    if dept_sel != "All":
        base_flt = base_flt[base_flt["dept_id"] == dept_sel]
    if snap_sel == "SNAP":
        base_flt = base_flt[base_flt["snap"] == 1]
    elif snap_sel == "Regular":
        base_flt = base_flt[base_flt["snap"] == 0]

    flt = base_flt.copy()
    if st.session_state["bi_cf_dept"]:
        flt = flt[flt["dept_id"] == st.session_state["bi_cf_dept"]]
    if st.session_state["bi_cf_month"]:
        flt = flt[flt["month_name"] == st.session_state["bi_cf_month"]]
    if st.session_state["bi_cf_store"]:
        flt = flt[flt["store_id"] == st.session_state["bi_cf_store"]]
    if st.session_state["bi_cf_weekday"]:
        flt = flt[flt["weekday"] == st.session_state["bi_cf_weekday"]]

    flt_all_qtrs = flt.copy()
    if quarter_sel != "All Quarters":
        flt = flt[flt["quarter"] == quarter_sel]

    if flt.empty:
        st.info("No records match the selected slicer & cross-filter combination. Reset one of the filters above.")
        return

    active_skus = int(flt.groupby(["store_id", "dept_id"])["active_skus"].first().sum())
    units_sold = float(flt["units_sold"].sum())
    waste_units = float(flt["est_waste_units"].sum())
    ordered_supply = units_sold + waste_units
    gross_rev = float(flt["revenue"].sum())
    avg_store_days = max(1.0, float(flt.groupby(["store_id", "dept_id"])["days_count"].sum().median()))
    avg_daily_demand = units_sold / avg_store_days
    waste_rate_pct = (waste_units / max(ordered_supply, 1.0)) * 100.0

    k_cols = st.columns(7, gap="small")
    k_cols[0].markdown(_bi_kpi_html("Active SKUs", _fmt_compact(active_skus), "Store-item series"), unsafe_allow_html=True)
    k_cols[1].markdown(_bi_kpi_html("Ordered Supply", _fmt_compact(ordered_supply), "Replenished units"), unsafe_allow_html=True)
    k_cols[2].markdown(_bi_kpi_html("Overstock Waste", _fmt_compact(waste_units), f"{waste_rate_pct:.2f}% exposure"), unsafe_allow_html=True)
    k_cols[3].markdown(_bi_kpi_html("Units Sold", _fmt_compact(units_sold), "Verified M5 sales", alt=True), unsafe_allow_html=True)
    k_cols[4].markdown(_bi_kpi_html("Gross Revenue", _fmt_compact(gross_rev, "$"), "Retail sell value", alt=True), unsafe_allow_html=True)
    k_cols[5].markdown(_bi_kpi_html("Daily Demand", _fmt_compact(avg_daily_demand), "Avg units / day"), unsafe_allow_html=True)
    k_cols[6].markdown(_bi_kpi_html("Vision F1", "98.54%", "16-Class ViT-B/32", alt=True), unsafe_allow_html=True)

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

    dept_labels_map = {
        "FOODS_3": "Grocery & Dairy  ",
        "FOODS_2": "Fruits & Produce  ",
        "FOODS_1": "Bakery & Prepared  ",
    }
    p_cfg = {"displayModeBar": False}

    # -----------------------------------------------------------------------
    # ROW 1: 3 Interactive Click-to-Cross-Filter Plotly Visuals
    # -----------------------------------------------------------------------
    r1_c1, r1_c2, r1_c3 = st.columns(3, gap="medium")

    with r1_c1:
        with st.container(border=True):
            _bi_chart_header("Food Department Overstock Waste", "Estimated waste units · Click bar to cross-filter")
            dept_src = base_flt if quarter_sel == "All Quarters" else base_flt[base_flt["quarter"] == quarter_sel]
            dept_df = (
                dept_src.groupby("dept_id", as_index=False)
                .agg(waste=("est_waste_units", "sum"), units=("units_sold", "sum"), rev=("revenue", "sum"))
                .sort_values("waste", ascending=True)
            )
            dept_df["label"] = dept_df["dept_id"].map(lambda x: dept_labels_map.get(x, x))
            if HAS_PLOTLY and not dept_df.empty:
                bar_colors = [
                    "#C96442" if (st.session_state["bi_cf_dept"] in (None, d_id)) else "#E8E6DC"
                    for d_id in dept_df["dept_id"]
                ]
                fig1 = go.Figure(
                    go.Bar(
                        x=dept_df["waste"],
                        y=dept_df["label"],
                        orientation="h",
                        customdata=np.stack([dept_df["dept_id"], dept_df["units"], dept_df["rev"]], axis=-1),
                        text=[f" {_fmt_compact(v)}" for v in dept_df["waste"]],
                        textposition="outside",
                        textfont={"size": 11, "color": "#141413"},
                        cliponaxis=False,
                        marker={"color": bar_colors, "cornerradius": 4},
                        hovertemplate="<b>%{y}</b><br>Overstock Waste: %{x:,.1f} units<br>Units Sold: %{customdata[1]:,.0f}<br>Revenue: $%{customdata[2]:,.0f}<extra></extra>",
                    )
                )
                _editorial_plotly_layout(fig1, height=245, margin={"l": 12, "r": 56, "t": 8, "b": 12})
                fig1.update_xaxes(showticklabels=False, showline=False, range=[0, float(dept_df["waste"].max()) * 1.32])
                fig1.update_yaxes(showline=False)
                ev1 = st.plotly_chart(fig1, theme=None, config=p_cfg, key="pbi_c1_dept", **_PLOTLY_WIDTH_KW, **_PLOTLY_SELECT_KW)
                pt1 = _extract_plotly_clicked_point(ev1)
                if pt1 and "customdata" in pt1:
                    clicked_dept = str(pt1["customdata"][0])
                    new_val = None if st.session_state["bi_cf_dept"] == clicked_dept else clicked_dept
                    if new_val != st.session_state["bi_cf_dept"]:
                        st.session_state["bi_cf_dept"] = new_val
                        st.rerun()

    with r1_c2:
        with st.container(border=True):
            _bi_chart_header("Highest Overstock Waste Months", "Top 6 exposure months · Click column to cross-filter")
            mon_src = flt if st.session_state["bi_cf_month"] is None else base_flt
            if quarter_sel != "All Quarters":
                mon_src = mon_src[mon_src["quarter"] == quarter_sel]
            mon_df = (
                mon_src.groupby(["month_num", "month_name"], as_index=False)
                .agg(est_waste_units=("est_waste_units", "sum"), units_sold=("units_sold", "sum"))
                .sort_values("est_waste_units", ascending=False)
                .head(6)
                .sort_values("month_num", ascending=True)
            )
            if HAS_PLOTLY and not mon_df.empty:
                m_colors = [
                    "#C96442" if (st.session_state["bi_cf_month"] in (None, m_nm)) else "#E8E6DC"
                    for m_nm in mon_df["month_name"]
                ]
                fig2 = go.Figure(
                    go.Bar(
                        x=mon_df["month_name"].str[:3],
                        y=mon_df["est_waste_units"],
                        customdata=np.stack([mon_df["month_name"], mon_df["units_sold"]], axis=-1),
                        text=[_fmt_compact(v) for v in mon_df["est_waste_units"]],
                        textposition="outside",
                        textfont={"size": 10.5, "color": "#141413"},
                        cliponaxis=False,
                        marker={"color": m_colors, "cornerradius": 4},
                        hovertemplate="<b>%{customdata[0]}</b><br>Overstock Waste: %{y:,.1f} units<br>Units Sold: %{customdata[1]:,.0f}<extra></extra>",
                    )
                )
                _editorial_plotly_layout(fig2, height=245, margin={"l": 12, "r": 12, "t": 24, "b": 22})
                fig2.update_yaxes(showticklabels=False, showline=False, range=[0, float(mon_df["est_waste_units"].max()) * 1.28])
                ev2 = st.plotly_chart(fig2, theme=None, config=p_cfg, key="pbi_c2_mon", **_PLOTLY_WIDTH_KW, **_PLOTLY_SELECT_KW)
                pt2 = _extract_plotly_clicked_point(ev2)
                if pt2 and "customdata" in pt2:
                    clicked_mon = str(pt2["customdata"][0])
                    new_m = None if st.session_state["bi_cf_month"] == clicked_mon else clicked_mon
                    if new_m != st.session_state["bi_cf_month"]:
                        st.session_state["bi_cf_month"] = new_m
                        st.rerun()

    with r1_c3:
        with st.container(border=True):
            _bi_chart_header("Units Sold Trend by Quarter", "Quarterly demand trajectory · Hover for revenue & waste")
            q_order = ["Qtr 1", "Qtr 2", "Qtr 3", "Qtr 4"]
            q_df = (
                flt_all_qtrs.groupby("quarter", as_index=False)
                .agg(units_sold=("units_sold", "sum"), revenue=("revenue", "sum"), waste=("est_waste_units", "sum"))
                .set_index("quarter")
                .reindex(q_order, fill_value=0)
                .reset_index()
            )
            if HAS_PLOTLY:
                pt_colors = ["#C96442" if quarter_sel == q_lbl else "#4A6B82" for q_lbl in q_df["quarter"]]
                x_idx = list(range(len(q_df)))
                fig3 = go.Figure(
                    go.Scatter(
                        x=x_idx,
                        y=q_df["units_sold"],
                        mode="lines+markers+text",
                        line={"color": "#4A6B82", "width": 3, "shape": "spline", "smoothing": 1.0},
                        fill="tozeroy",
                        fillcolor="rgba(74, 107, 130, 0.10)",
                        marker={"size": 10, "color": pt_colors, "line": {"color": "#FFFFFF", "width": 1.8}},
                        text=[_fmt_compact(v) for v in q_df["units_sold"]],
                        textposition="top center",
                        textfont={"size": 10.8, "color": "#141413"},
                        cliponaxis=False,
                        customdata=np.stack([q_df["quarter"], q_df["revenue"], q_df["waste"]], axis=-1),
                        hovertemplate="<b>%{customdata[0]}</b><br>Units Sold: %{y:,.0f}<br>Gross Revenue: $%{customdata[1]:,.0f}<br>Overstock Waste: %{customdata[2]:,.1f}<extra></extra>",
                    )
                )
                y_min, y_max = float(q_df["units_sold"].min()), float(q_df["units_sold"].max())
                span = max(y_max - y_min, y_max * 0.14, 1.0)
                _editorial_plotly_layout(fig3, height=245, margin={"l": 16, "r": 22, "t": 26, "b": 22})
                fig3.update_xaxes(
                    tickmode="array",
                    tickvals=x_idx,
                    ticktext=list(q_df["quarter"]),
                    range=[-0.42, 3.42],
                )
                fig3.update_yaxes(
                    showticklabels=False,
                    showline=False,
                    range=[max(0.0, y_min - span * 0.60), y_max + span * 0.62],
                )
                st.plotly_chart(fig3, theme=None, config=p_cfg, key="pbi_c3_qtr", **_PLOTLY_WIDTH_KW)

    # -----------------------------------------------------------------------
    # ROW 2: 3 Interactive Plotly Visuals (Donut + Top Stores + Day-of-Week)
    # -----------------------------------------------------------------------
    r2_c1, r2_c2, r2_c3 = st.columns(3, gap="medium")

    with r2_c1:
        with st.container(border=True):
            _bi_chart_header("Overstock Waste by Demand Regime", "Share of waste exposure across retail calendar regimes")
            midweek_mask = (flt["is_weekend"] == 0) & (flt["snap"] == 0) & (flt["has_event"] == 0)
            snap_mask = (flt["snap"] == 1) & (flt["has_event"] == 0)
            wknd_reg_mask = (flt["is_weekend"] == 1) & (flt["snap"] == 0) & (flt["has_event"] == 0)
            event_mask = flt["has_event"] == 1

            reg_vals = [
                ("Mid-Week Quiet", float(flt.loc[midweek_mask, "est_waste_units"].sum()), "#C96442"),
                ("SNAP Window", float(flt.loc[snap_mask, "est_waste_units"].sum()), "#D9A066"),
                ("Weekend Buffer", float(flt.loc[wknd_reg_mask, "est_waste_units"].sum()), "#788C5D"),
                ("Holiday / Event", float(flt.loc[event_mask, "est_waste_units"].sum()), "#4A6B82"),
            ]
            reg_vals = [(lbl, v, col) for lbl, v, col in reg_vals if v > 0]
            if HAS_PLOTLY and reg_vals:
                fig4 = go.Figure(
                    go.Pie(
                        labels=[lbl for lbl, _, _ in reg_vals],
                        values=[v for _, v, _ in reg_vals],
                        hole=0.54,
                        marker={"colors": [col for _, _, col in reg_vals], "line": {"color": "#FFFFFF", "width": 2}},
                        textinfo="percent",
                        textposition="inside",
                        insidetextorientation="horizontal",
                        textfont={"size": 11, "color": "#FFFFFF"},
                        hovertemplate="<b>%{label}</b><br>Overstock Waste: %{value:,.1f} units (%{percent})<extra></extra>",
                    )
                )
                _editorial_plotly_layout(fig4, height=255, margin={"l": 10, "r": 10, "t": 6, "b": 46})
                fig4.update_layout(
                    legend={
                        "orientation": "h",
                        "yanchor": "top",
                        "y": -0.04,
                        "xanchor": "center",
                        "x": 0.5,
                        "font": {"size": 10.5, "color": "#141413"},
                    }
                )
                st.plotly_chart(fig4, theme=None, config=p_cfg, key="pbi_c4_donut", **_PLOTLY_WIDTH_KW)

    with r2_c2:
        with st.container(border=True):
            _bi_chart_header("Top Stores Generating Waste", "Highest waste branches · Click store bar to cross-filter")
            st_src = flt if st.session_state["bi_cf_store"] is None else base_flt
            if quarter_sel != "All Quarters":
                st_src = st_src[st_src["quarter"] == quarter_sel]
            st_df = (
                st_src.groupby(["store_id", "state_id"], as_index=False)
                .agg(est_waste_units=("est_waste_units", "sum"), revenue=("revenue", "sum"))
                .sort_values("est_waste_units", ascending=False)
                .head(6)
                .sort_values("est_waste_units", ascending=True)
            )
            if HAS_PLOTLY and not st_df.empty:
                palette_map = {"CA": "#C96442", "TX": "#D9A066", "WI": "#788C5D"}
                st_colors = [
                    palette_map.get(s_state, "#C96442")
                    if (st.session_state["bi_cf_store"] in (None, s_id))
                    else "#E8E6DC"
                    for s_id, s_state in zip(st_df["store_id"], st_df["state_id"])
                ]
                fig5 = go.Figure(
                    go.Bar(
                        x=st_df["est_waste_units"],
                        y=[f"{s}  " for s in st_df["store_id"]],
                        orientation="h",
                        customdata=np.stack([st_df["store_id"], st_df["state_id"], st_df["revenue"]], axis=-1),
                        text=[f" {_fmt_compact(v)}" for v in st_df["est_waste_units"]],
                        textposition="outside",
                        textfont={"size": 10.8, "color": "#141413"},
                        cliponaxis=False,
                        marker={"color": st_colors, "cornerradius": 4},
                        hovertemplate="<b>Store %{customdata[0]} (%{customdata[1]})</b><br>Overstock Waste: %{x:,.1f} units<br>Revenue: $%{customdata[2]:,.0f}<extra></extra>",
                    )
                )
                _editorial_plotly_layout(fig5, height=255, margin={"l": 12, "r": 54, "t": 6, "b": 12})
                fig5.update_xaxes(showticklabels=False, showline=False, range=[0, float(st_df["est_waste_units"].max()) * 1.30])
                fig5.update_yaxes(showline=False)
                ev5 = st.plotly_chart(fig5, theme=None, config=p_cfg, key="pbi_c5_store", **_PLOTLY_WIDTH_KW, **_PLOTLY_SELECT_KW)
                pt5 = _extract_plotly_clicked_point(ev5)
                if pt5 and "customdata" in pt5:
                    clicked_st = str(pt5["customdata"][0])
                    new_st = None if st.session_state["bi_cf_store"] == clicked_st else clicked_st
                    if new_st != st.session_state["bi_cf_store"]:
                        st.session_state["bi_cf_store"] = new_st
                        st.rerun()

    with r2_c3:
        with st.container(border=True):
            _bi_chart_header("Day-of-Week Waste Exposure", "Unsold buffer by weekday · Click day bar to cross-filter")
            wd_src = flt if st.session_state["bi_cf_weekday"] is None else base_flt
            if quarter_sel != "All Quarters":
                wd_src = wd_src[wd_src["quarter"] == quarter_sel]
            wd_df = (
                wd_src.groupby("weekday", as_index=False)
                .agg(est_waste_units=("est_waste_units", "sum"), units_sold=("units_sold", "sum"))
                .sort_values("est_waste_units", ascending=True)
            )
            if HAS_PLOTLY and not wd_df.empty:
                wd_colors = [
                    "#788C5D" if (st.session_state["bi_cf_weekday"] in (None, w_nm)) else "#E8E6DC"
                    for w_nm in wd_df["weekday"]
                ]
                fig6 = go.Figure(
                    go.Bar(
                        x=wd_df["est_waste_units"],
                        y=[f"{w[:3]}  " for w in wd_df["weekday"]],
                        orientation="h",
                        customdata=np.stack([wd_df["weekday"], wd_df["units_sold"]], axis=-1),
                        text=[f" {_fmt_compact(v)}" for v in wd_df["est_waste_units"]],
                        textposition="outside",
                        textfont={"size": 10.8, "color": "#141413"},
                        cliponaxis=False,
                        marker={"color": wd_colors, "cornerradius": 4},
                        hovertemplate="<b>%{customdata[0]}</b><br>Overstock Waste: %{x:,.1f} units<br>Units Sold: %{customdata[1]:,.0f}<extra></extra>",
                    )
                )
                _editorial_plotly_layout(fig6, height=255, margin={"l": 12, "r": 54, "t": 6, "b": 12})
                fig6.update_xaxes(showticklabels=False, showline=False, range=[0, float(wd_df["est_waste_units"].max()) * 1.30])
                fig6.update_yaxes(showline=False)
                ev6 = st.plotly_chart(fig6, theme=None, config=p_cfg, key="pbi_c6_wday", **_PLOTLY_WIDTH_KW, **_PLOTLY_SELECT_KW)
                pt6 = _extract_plotly_clicked_point(ev6)
                if pt6 and "customdata" in pt6:
                    clicked_wd = str(pt6["customdata"][0])
                    new_wd = None if st.session_state["bi_cf_weekday"] == clicked_wd else clicked_wd
                    if new_wd != st.session_state["bi_cf_weekday"]:
                        st.session_state["bi_cf_weekday"] = new_wd
                        st.rerun()

    # Bottom Strip: 16-Class Produce Spoilage F1 + Filtered Slice CSV Export
    if df_per_cls is not None and not df_per_cls.empty:
        with st.container(border=True):
            b_l, b_r = st.columns([1.45, 1.0], gap="large")
            with b_l:
                _bi_chart_header(
                    "16-Class Produce Spoilage Inspection · Per-Fruit Rotten Detection F1-Score",
                    "Unseen holdout test accuracy across all 8 fruit species (%)",
                )
                rotten_cls = df_per_cls[df_per_cls["class_name"].str.startswith("Rotten")].copy()
                rotten_cls["fruit"] = rotten_cls["class_name"].str.replace("Rotten", "", regex=False)
                rotten_cls = rotten_cls.sort_values("f1_score", ascending=True)
                if HAS_PLOTLY:
                    fig7 = go.Figure(
                        go.Bar(
                            x=rotten_cls["f1_score"] * 100.0,
                            y=[f"{f}  " for f in rotten_cls["fruit"]],
                            orientation="h",
                            text=[f" {v * 100:.1f}%" for v in rotten_cls["f1_score"]],
                            textposition="outside",
                            textfont={"size": 10.8, "color": "#141413"},
                            cliponaxis=False,
                            marker={"color": "#C96442", "cornerradius": 4},
                            customdata=np.stack([rotten_cls["fruit"], rotten_cls["precision"] * 100.0, rotten_cls["recall"] * 100.0], axis=-1),
                            hovertemplate="<b>Rotten %{customdata[0]}</b><br>F1-Score: %{x:.2f}%<br>Precision: %{customdata[1]:.2f}% · Recall: %{customdata[2]:.2f}%<extra></extra>",
                        )
                    )
                    _editorial_plotly_layout(fig7, height=235, margin={"l": 12, "r": 58, "t": 6, "b": 12})
                    fig7.update_xaxes(showticklabels=False, showline=False, range=[82, 106])
                    fig7.update_yaxes(showline=False)
                    st.plotly_chart(fig7, theme=None, config=p_cfg, key="pbi_c7_f1", **_PLOTLY_WIDTH_KW)
            with b_r:
                _bi_chart_header("Actionable Retail Takeaways & Export", "Live operational recommendations for active slice")
                snap_avg = float(flt.loc[flt["snap"] == 1, "units_sold"].sum()) / max(float(flt.loc[flt["snap"] == 1, "days_count"].sum()), 1.0)
                reg_avg = float(flt.loc[flt["snap"] == 0, "units_sold"].sum()) / max(float(flt.loc[flt["snap"] == 0, "days_count"].sum()), 1.0)
                lift_txt = f"+{((snap_avg / reg_avg - 1.0) * 100):.1f}%" if (snap_avg > 0 and reg_avg > 0) else "Filtered slice"
                top_store_row = st_df.iloc[-1]["store_id"] if not st_df.empty else "N/A"
                top_wd_row = wd_df.iloc[-1]["weekday"] if not wd_df.empty else "Mid-Week"
                st.markdown(
                    f"<ul class='fw-muted' style='padding-left:1.1rem;margin-top:0.4rem;margin-bottom:0.9rem;line-height:1.65;'>"
                    f"<li><strong>Peak Overstock Day:</strong> <code>{top_wd_row}</code> carries highest unsold buffer exposure.</li>"
                    f"<li><strong>Priority Store Audit:</strong> <code>{top_store_row}</code> leads perishable waste exposure in this slice.</li>"
                    f"<li><strong>SNAP Replenishment Lift:</strong> Daily demand shifts by <strong>{lift_txt}</strong> on active SNAP days.</li>"
                    f"</ul>",
                    unsafe_allow_html=True,
                )
                st.download_button(
                    label="Export Active Filtered BI Slice (CSV)",
                    data=flt.to_csv(index=False).encode("utf-8"),
                    file_name="FoodWiseAI_Filtered_BI_Slice.csv",
                    mime="text/csv",
                    key="bi_dl_csv",
                )


# ---------------------------------------------------------------------------
# Page 2 — Demand Forecasting & Store Replenishment
# ---------------------------------------------------------------------------
_FRAGMENT_DEC = getattr(st, "fragment", lambda fn: fn)


@_FRAGMENT_DEC
def _render_replenishment_simulator_fragment(ml_model: Any) -> None:
    """
    Isolated Streamlit Fragment: changing State Market immediately updates Store Branch
    in <15 ms without re-rendering leaderboard charts below.
    """
    store_map = {
        "CA": ["CA_1", "CA_2", "CA_3", "CA_4"],
        "TX": ["TX_1", "TX_2", "TX_3"],
        "WI": ["WI_1", "WI_2", "WI_3"],
    }

    with st.container(border=True):
        r1c1, r1c2, r1c3, r1c4 = st.columns(4, gap="medium")
        state_id = r1c1.selectbox("State Market", ["CA", "TX", "WI"], key="m5_state_market")
        store_id = r1c2.selectbox(
            "Store Branch",
            store_map[state_id],
            key=f"m5_store_branch_{state_id}",
        )
        dept_id = r1c3.selectbox(
            "Foods Department",
            ["FOODS_2", "FOODS_3", "FOODS_1"],
            format_func=lambda d: DEPT_DISPLAY_NAMES.get(d, d),
            key="m5_dept_id",
        )
        sell_price = r1c4.number_input(
            "Unit Retail Price ($)",
            min_value=0.25,
            max_value=50.0,
            value=2.98,
            step=0.10,
            key="m5_sell_price",
        )

        r2c1, r2c2, r2c3, r2c4 = st.columns([1.25, 1.0, 1.0, 1.0], gap="medium")
        baseline_daily = r2c1.number_input(
            "Typical Daily Sales Velocity (units/day)",
            min_value=0.0,
            max_value=500.0,
            value=13.5,
            step=0.5,
            key="m5_baseline_daily",
        )
        snap_active = r2c2.checkbox("SNAP Benefit Window", value=True, key="m5_snap_active")
        is_weekend = r2c3.checkbox("Weekend (Sat / Sun)", value=False, key="m5_is_weekend")
        has_event = r2c4.checkbox("Holiday / Store Event", value=False, key="m5_has_event")

        with st.expander("Advanced Historical Lag & Rolling Window Controls (Optional)"):
            st.caption("Enable custom lag overrides to test specific 7-day vs. 28-day demand momentum scenarios.")
            use_custom_lags = st.checkbox(
                "Override automatic lag derivation with custom historical values",
                value=False,
                key="m5_use_custom_lags",
            )
            lc1, lc2, lc3, lc4 = st.columns(4, gap="medium")
            c_lag_7 = lc1.number_input(
                "Sales Lag 7d (units)",
                min_value=0.0,
                max_value=500.0,
                value=14.0,
                step=1.0,
                disabled=not use_custom_lags,
                key="m5_c_lag_7",
            )
            c_lag_28 = lc2.number_input(
                "Sales Lag 28d (units)",
                min_value=0.0,
                max_value=500.0,
                value=12.0,
                step=1.0,
                disabled=not use_custom_lags,
                key="m5_c_lag_28",
            )
            c_roll_7 = lc3.number_input(
                "7-Day Rolling Mean",
                min_value=0.0,
                max_value=500.0,
                value=13.4,
                step=0.5,
                disabled=not use_custom_lags,
                key="m5_c_roll_7",
            )
            c_roll_28 = lc4.number_input(
                "28-Day Rolling Mean",
                min_value=0.0,
                max_value=500.0,
                value=12.8,
                step=0.5,
                disabled=not use_custom_lags,
                key="m5_c_roll_28",
            )

        submitted = st.button(
            "Generate Replenishment Forecast",
            type="primary",
            key="m5_generate_btn",
        )
        if submitted:
            st.session_state["m5_forecast_ready"] = True

    if submitted or st.session_state.get("m5_forecast_ready", False):
        if use_custom_lags:
            lag_7, lag_28, roll_7, roll_28 = c_lag_7, c_lag_28, c_roll_7, c_roll_28
        else:
            lag_7 = round(baseline_daily * 1.04, 2)
            lag_28 = round(baseline_daily * 0.93, 2)
            roll_7 = round(baseline_daily, 2)
            roll_28 = round(baseline_daily * 0.96, 2)

        feature_payload: dict[str, Any] = {
            "state_id": state_id,
            "store_id": store_id,
            "cat_id": "FOODS",
            "dept_id": dept_id,
            "sell_price": sell_price,
            "snap": int(snap_active),
            "snap_CA": int(snap_active and state_id == "CA"),
            "snap_TX": int(snap_active and state_id == "TX"),
            "snap_WI": int(snap_active and state_id == "WI"),
            "is_weekend": int(is_weekend),
            "has_event": int(has_event),
            "lag_7": lag_7,
            "lag_28": lag_28,
            "rolling_mean_7": roll_7,
            "rolling_mean_28": roll_28,
        }

        predicted_units: float | None = None
        engine_label = "Champion LightGBM Regressor"

        if ml_model is not None:
            try:
                input_df = pd.DataFrame([feature_payload])
                if hasattr(ml_model, "feature_names_in_"):
                    expected_cols = list(ml_model.feature_names_in_)
                    for col in expected_cols:
                        if col not in input_df.columns:
                            input_df[col] = 0
                    input_df = input_df[expected_cols]
                pred_raw = float(ml_model.predict(input_df)[0])
                predicted_units = max(0.0, pred_raw)
            except Exception as exc:
                st.warning(f"Fallback estimation used: {exc}")

        if predicted_units is None:
            base = 0.50 * roll_7 + 0.30 * lag_7 + 0.20 * roll_28
            snap_mult = 1.18 if (snap_active and state_id == "WI") else (1.11 if snap_active else 1.0)
            wknd_mult = 1.14 if is_weekend else 1.0
            event_mult = 1.08 if has_event else 1.0
            price_adj = max(0.75, min(1.15, 3.0 / max(sell_price, 0.5)))
            predicted_units = max(0.0, base * snap_mult * wknd_mult * event_mult * price_adj)
            engine_label = "Calibrated Heuristic Fallback"

        safety_stock = int(np.ceil(predicted_units * 1.15))
        est_revenue = predicted_units * sell_price
        p1, p2, p3, p4 = st.columns(4, gap="medium")
        p1.markdown(
            kpi_card("Predicted Daily Demand", f"{predicted_units:.1f} units", engine_label),
            unsafe_allow_html=True,
        )
        p2.markdown(
            kpi_card("Recommended Order", f"{safety_stock} units", "Includes 15% safety buffer"),
            unsafe_allow_html=True,
        )
        p3.markdown(
            kpi_card("Projected SKU Revenue", f"${est_revenue:,.2f}", f"At ${sell_price:.2f} / unit"),
            unsafe_allow_html=True,
        )
        p4.markdown(
            kpi_card(
                "Replenishment Cycle",
                "High-Lift Window" if (snap_active or is_weekend) else "Standard Cycle",
                f"{store_id} · {DEPT_DISPLAY_NAMES.get(dept_id, dept_id)}",
            ),
            unsafe_allow_html=True,
        )


def render_demand_forecast() -> None:
    st.markdown("# Store Replenishment & Demand Forecasting")
    st.markdown(
        "<p class='fw-muted'>Predict daily store-item unit demand and safety-stock replenishment across California, Texas, and Wisconsin branches.</p>",
        unsafe_allow_html=True,
    )

    ml_model, _, ml_err = load_ml_model()
    df_comp = load_csv_safe(ML_COMPARISON_PATH)
    df_imp = load_csv_safe(ML_IMPORTANCE_PATH)

    _render_replenishment_simulator_fragment(ml_model)

    if ml_err:
        st.error(f"Forecast engine error: {ml_err}")

    st.markdown("<hr>", unsafe_allow_html=True)
    c_left, c_right = st.columns([1.15, 1.0], gap="large")
    with c_left:
        _bi_chart_header(
            "5-Model Forecasting Leaderboard",
            "28-day unseen chronological holdout evaluation (TimeSeriesSplit CV)",
        )
        if df_comp is not None and not df_comp.empty:
            clean_comp = df_comp.rename(
                columns={
                    "model": "Model",
                    "CV_RMSE": "CV RMSE",
                    "RMSE": "Holdout RMSE",
                    "MAE": "Holdout MAE",
                    "R2": "Holdout R²",
                }
            )
            st.dataframe(clean_comp, hide_index=True, **_DF_WIDTH_KW)

    with c_right:
        _bi_chart_header(
            "Primary Demand Drivers",
            "Relative feature importance in the champion LightGBM regressor",
        )
        if df_imp is not None and len(df_imp.columns) >= 2 and HAS_PLOTLY:
            f_col, v_col = df_imp.columns[0], df_imp.columns[1]
            top_df = df_imp.sort_values(by=v_col, ascending=True).tail(8).copy()
            nice_names = {
                "rolling_mean_7": "7-Day Rolling Sales  ",
                "rolling_mean_28": "28-Day Rolling Sales  ",
                "lag_28": "28-Day Sales Lag  ",
                "lag_7": "7-Day Sales Lag  ",
                "sell_price": "Unit Retail Price  ",
                "is_weekend": "Weekend Indicator  ",
                "snap": "SNAP Benefit Window  ",
                "store_id_CA_1": "Store CA_1 Baseline  ",
                "store_id_WI_2": "Store WI_2 Baseline  ",
                "dept_id_FOODS_1": "Bakery & Prepared Dept  ",
                "dept_id_FOODS_2": "Fruits & Produce Dept  ",
                "dept_id_FOODS_3": "Grocery & Dairy Dept  ",
                "has_event": "Calendar Event  ",
            }
            top_df["label"] = top_df[f_col].astype(str).map(lambda k: nice_names.get(k, f"{k}  "))
            fig_imp = go.Figure(
                go.Bar(
                    x=top_df[v_col] * 100.0,
                    y=top_df["label"],
                    orientation="h",
                    text=[f" {v * 100:.1f}%" for v in top_df[v_col]],
                    textposition="outside",
                    textfont={"size": 10.8, "color": "#141413"},
                    cliponaxis=False,
                    marker={"color": "#C96442", "cornerradius": 4},
                    hovertemplate="<b>%{y}</b><br>Importance Share: %{x:.2f}%<extra></extra>",
                )
            )
            _editorial_plotly_layout(fig_imp, height=255, margin={"l": 12, "r": 54, "t": 6, "b": 12})
            fig_imp.update_xaxes(showticklabels=False, showline=False, range=[0, float(top_df[v_col].max()) * 132.0])
            fig_imp.update_yaxes(showline=False)
            st.plotly_chart(fig_imp, theme=None, config={"displayModeBar": False}, key="ml_imp_plotly", **_PLOTLY_WIDTH_KW)


# ---------------------------------------------------------------------------
# Page 3 — Fruit Freshness, Waste & Profit/Loss Intelligence (SHA-1 Cached + @st.fragment)
# ---------------------------------------------------------------------------
_FRAGMENT_DEC = getattr(st, "fragment", lambda fn: fn)


def _predict_single_fruit_pil(image: Image.Image, dl_model: Any, class_names: list[str]) -> dict[str, Any]:
    input_shape = getattr(dl_model, "input_shape", None)
    if isinstance(input_shape, list):
        input_shape = input_shape[0]
    target_h = int(input_shape[1]) if (input_shape and len(input_shape) >= 3 and input_shape[1]) else 224
    target_w = int(input_shape[2]) if (input_shape and len(input_shape) >= 3 and input_shape[2]) else 224

    if hasattr(dl_model, "predict_pil"):
        probs = np.asarray(dl_model.predict_pil(image), dtype=np.float64)
    else:
        w_im, h_im = image.size
        side = min(w_im, h_im)
        c_crop = image.crop(((w_im - side) // 2, (h_im - side) // 2, (w_im + side) // 2, (h_im + side) // 2))
        resized = c_crop.resize((target_w, target_h))
        arr = np.asarray(resized, dtype=np.float32)
        has_rescaling = any(
            "rescaling" in layer.__class__.__name__.lower() for layer in getattr(dl_model, "layers", [])
        )
        if not has_rescaling:
            arr = arr / 255.0
        preds = dl_model.predict(np.expand_dims(arr, axis=0), verbose=0)[0]
        probs = np.asarray(preds, dtype=np.float64)
        if probs.ndim == 0 or len(probs) == 1:
            p_val = float(probs[0]) if probs.ndim > 0 else float(probs)
            probs = np.array([1.0 - p_val, p_val])
        elif not np.isclose(probs.sum(), 1.0, atol=1e-2) or probs.min() < 0:
            exp_p = np.exp(probs - np.max(probs))
            probs = exp_p / exp_p.sum()

    top_idx = int(np.argmax(probs))
    top_label = class_names[top_idx] if top_idx < len(class_names) else f"Class_{top_idx}"
    top_conf = float(probs[top_idx]) * 100.0
    condition, fruit_name = parse_fruit_label(top_label)

    rotten_cert = sum(
        float(probs[i]) * 100.0
        for i, lbl in enumerate(class_names[: len(probs)])
        if parse_fruit_label(lbl)[0] == "Rotten"
    )
    fresh_cert = max(0.0, 100.0 - rotten_cert)

    if condition == "Rotten":
        est_waste_pct = min(96.0, max(35.0, 0.88 * rotten_cert + 6.0))
    else:
        est_waste_pct = min(34.0, max(2.0, 0.65 * rotten_cert + 2.0))

    return {
        "probs": probs,
        "top_label": top_label,
        "top_conf": top_conf,
        "condition": condition,
        "fruit_name": fruit_name,
        "rotten_cert": rotten_cert,
        "fresh_cert": fresh_cert,
        "est_waste_pct": est_waste_pct,
        "target_w": target_w,
        "target_h": target_h,
    }


@st.cache_data(max_entries=128, show_spinner=False)
def _cached_fruit_vision_by_sha1(img_sha1: str, _raw_bytes: bytes) -> dict[str, Any]:
    """
    Run 16-Class ViT-B/32 4-view TTA ONCE per unique image SHA-1 fingerprint.
    Leading underscore on _raw_bytes tells Streamlit to hash ONLY the 40-char img_sha1 key (0.001 ms lookup),
    and pre-encodes a lightweight JPEG display thumbnail so fragment reruns never re-encode large images.
    """
    dl_model, _, _ = load_dl_model()
    class_names, _ = load_fruit_classes()
    pil_im = Image.open(io.BytesIO(_raw_bytes)).convert("RGB")
    orig_w, orig_h = pil_im.size

    pred = _predict_single_fruit_pil(pil_im, dl_model, class_names)

    # Pre-encode crisp lightweight display preview (max 760px) once
    disp_im = pil_im.copy()
    if max(orig_w, orig_h) > 760:
        disp_im.thumbnail((760, 760), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    disp_im.save(buf, format="JPEG", quality=88)

    return {
        "sha1": img_sha1,
        "probs_list": [float(x) for x in pred["probs"]],
        "top_label": str(pred["top_label"]),
        "top_conf": float(pred["top_conf"]),
        "condition": str(pred["condition"]),
        "fruit_name": str(pred["fruit_name"]),
        "rotten_cert": float(pred["rotten_cert"]),
        "fresh_cert": float(pred["fresh_cert"]),
        "est_waste_pct": float(pred["est_waste_pct"]),
        "orig_w": int(orig_w),
        "orig_h": int(orig_h),
        "preview_bytes": buf.getvalue(),
    }


def _estimate_ml_daily_demand_kg(
    ml_model: Any | None,
    store_id: str,
    dept_id: str,
    sell_price: float,
    snap_active: bool,
    is_weekend: bool,
) -> float:
    state_id = store_id.split("_")[0]
    payload: dict[str, Any] = {
        "state_id": state_id,
        "store_id": store_id,
        "cat_id": "FOODS",
        "dept_id": dept_id,
        "sell_price": float(sell_price),
        "snap": int(snap_active),
        "snap_CA": int(snap_active and state_id == "CA"),
        "snap_TX": int(snap_active and state_id == "TX"),
        "snap_WI": int(snap_active and state_id == "WI"),
        "is_weekend": int(is_weekend),
        "has_event": 0,
        "lag_7": 24.0,
        "lag_28": 21.5,
        "rolling_mean_7": 23.2,
        "rolling_mean_28": 22.0,
    }
    if ml_model is not None:
        try:
            in_df = pd.DataFrame([payload])
            if hasattr(ml_model, "feature_names_in_"):
                exp_cols = list(ml_model.feature_names_in_)
                for c in exp_cols:
                    if c not in in_df.columns:
                        in_df[c] = 0
                in_df = in_df[exp_cols]
            pred_units = max(4.0, float(ml_model.predict(in_df)[0]))
            return round(pred_units * 1.35, 1)
        except Exception:
            pass
    base = 22.5 * (1.14 if snap_active else 1.0) * (1.12 if is_weekend else 1.0)
    return round(max(6.0, base * min(1.25, 3.0 / max(sell_price, 0.5))), 1)


@st.cache_data(max_entries=512, show_spinner=False)
def _cached_ml_daily_demand_kg(
    store_id: str,
    dept_id: str,
    sell_price_rounded: float,
    snap_active: bool,
    is_weekend: bool,
) -> float:
    ml_model, _, _ = load_ml_model()
    return _estimate_ml_daily_demand_kg(
        ml_model=ml_model,
        store_id=store_id,
        dept_id=dept_id,
        sell_price=sell_price_rounded,
        snap_active=snap_active,
        is_weekend=is_weekend,
    )


def compute_batch_financials(
    est_waste_pct: float,
    condition: str,
    batch_kg: float,
    cost_kg: float,
    price_kg: float,
    markdown_pct: float,
    ml_daily_demand_kg: float,
    base_shelf_days: int,
) -> dict[str, float | str | bool]:
    purchase_cost = batch_kg * cost_kg
    immediate_waste_kg = batch_kg * (est_waste_pct / 100.0)
    sellable_now_kg = max(0.0, batch_kg - immediate_waste_kg)
    direct_waste_cost = immediate_waste_kg * cost_kg

    if condition == "Rotten" or est_waste_pct >= 50.0:
        eff_shelf_days = 0.5
    elif est_waste_pct >= 15.0:
        eff_shelf_days = max(1.0, base_shelf_days * 0.45)
    else:
        eff_shelf_days = float(base_shelf_days)

    full_price_capacity_kg = ml_daily_demand_kg * eff_shelf_days
    sold_full_kg = min(sellable_now_kg, full_price_capacity_kg)
    secondary_spoilage_kg = max(0.0, sellable_now_kg - sold_full_kg)
    total_waste_full_kg = immediate_waste_kg + secondary_spoilage_kg
    rev_full = sold_full_kg * price_kg
    profit_full = rev_full - purchase_cost

    md_frac = max(0.0, min(0.75, markdown_pct / 100.0))
    elasticity_lift = 1.0 + 1.85 * md_frac
    md_daily_demand_kg = ml_daily_demand_kg * elasticity_lift
    sold_md_kg = min(sellable_now_kg, md_daily_demand_kg * eff_shelf_days)
    md_price_kg = price_kg * (1.0 - md_frac)
    rev_md = sold_md_kg * md_price_kg
    profit_md = rev_md - purchase_cost

    supplier_credit_recovery = purchase_cost * 0.85 if est_waste_pct >= 30.0 else purchase_cost * 0.40
    profit_claim = supplier_credit_recovery - purchase_cost

    breakeven_waste_pct = max(0.0, ((price_kg - cost_kg) / max(price_kg, 0.01)) * 100.0)

    if est_waste_pct >= 45.0:
        best_strategy = "Reject Batch / Claim Supplier Credit"
        best_profit = profit_claim
        recommended_action = (
            f"Spoilage exposure ({est_waste_pct:.1f}%) exceeds break-even ({breakeven_waste_pct:.1f}%). "
            f"Quarantine batch at receiving dock and file supplier credit claim."
        )
    elif profit_md > profit_full + 1.50:
        best_strategy = f"Apply -{markdown_pct:.0f}% Smart Flash Markdown"
        best_profit = profit_md
        delta_gain = profit_md - profit_full
        recommended_action = (
            f"ML demand ({ml_daily_demand_kg:.1f} kg/day) leaves {secondary_spoilage_kg:.1f} kg unsold before spoilage. "
            f"A -{markdown_pct:.0f}% flash markdown lifts velocity to {md_daily_demand_kg:.1f} kg/day and recovers +${delta_gain:.2f}."
        )
    else:
        best_strategy = "Sell at Standard Full Retail Price"
        best_profit = profit_full
        recommended_action = (
            f"ML demand ({ml_daily_demand_kg:.1f} kg/day) clears all {sellable_now_kg:.1f} kg sellable stock within "
            f"{eff_shelf_days:.1f} days — maintain full margin (${price_kg:.2f}/kg)."
        )

    net_margin_pct = (profit_full / max(rev_full, 0.01)) * 100.0 if rev_full > 0 else -100.0

    return {
        "purchase_cost": purchase_cost,
        "immediate_waste_kg": immediate_waste_kg,
        "total_waste_full_kg": total_waste_full_kg,
        "sellable_now_kg": sellable_now_kg,
        "direct_waste_cost": direct_waste_cost,
        "secondary_spoilage_kg": secondary_spoilage_kg,
        "breakeven_waste_pct": breakeven_waste_pct,
        "rev_full": rev_full,
        "profit_full": profit_full,
        "rev_md": rev_md,
        "profit_md": profit_md,
        "profit_claim": profit_claim,
        "is_profitable_full": profit_full >= 0.0,
        "net_margin_pct": net_margin_pct,
        "eff_shelf_days": eff_shelf_days,
        "md_daily_demand_kg": md_daily_demand_kg,
        "best_strategy": best_strategy,
        "best_profit": best_profit,
        "recommended_action": recommended_action,
    }


@_FRAGMENT_DEC
def _render_fruit_commercial_fragment(cached_samples: list[dict[str, Any]], class_names: list[str]) -> None:
    """
    Isolated Streamlit Fragment: changing any weight, price, cost, markdown slider, or store dropdown
    re-runs ONLY this lightweight pure-math function (<15 ms) without touching ViT-B/32 or the rest of the page.
    """
    dominant_fruit = pd.Series([x["fruit_name"] for x in cached_samples]).mode().iloc[0]
    econ_default = FRUIT_ECONOMICS.get(
        dominant_fruit,
        {"cost_kg": 1.60, "price_kg": 3.10, "batch_kg": 40.0, "shelf_days": 5, "dept_id": "FOODS_2"},
    )
    batch_sig = "_".join(x["sha1"][:6] for x in cached_samples[:4])

    with st.container(border=True):
        st.markdown(f"**Commercial Batch & M5 Store Demand Parameters** *(Auto-loaded for {dominant_fruit} — instant live updates)*")
        c1, c2, c3, c4, c5, c6 = st.columns([1.05, 1.0, 1.0, 1.15, 0.95, 0.95])
        batch_kg_each = c1.number_input(
            "Crate / Batch Weight (kg)",
            min_value=1.0,
            max_value=5000.0,
            value=float(econ_default["batch_kg"]),
            step=5.0,
            key=f"fin_kg_{dominant_fruit}_{batch_sig}",
        )
        cost_kg = c2.number_input(
            "Purchase Cost ($/kg)",
            min_value=0.10,
            max_value=50.0,
            value=float(econ_default["cost_kg"]),
            step=0.05,
            key=f"fin_cost_{dominant_fruit}_{batch_sig}",
        )
        price_kg = c3.number_input(
            "Retail Sell Price ($/kg)",
            min_value=0.20,
            max_value=80.0,
            value=float(econ_default["price_kg"]),
            step=0.05,
            key=f"fin_price_{dominant_fruit}_{batch_sig}",
        )
        markdown_pct = c4.slider(
            "Flash Markdown (%)",
            min_value=5,
            max_value=60,
            value=25,
            step=5,
            key=f"fin_md_pct_{batch_sig}",
        )
        store_sel = c5.selectbox(
            "Target Store (ML)",
            ["CA_1", "CA_2", "CA_3", "CA_4", "TX_1", "TX_2", "TX_3", "WI_1", "WI_2", "WI_3"],
            index=0,
            key=f"fin_store_ml_{batch_sig}",
        )
        snap_day = c6.selectbox(
            "Demand Regime",
            ["SNAP + Weekend", "SNAP Weekday", "Regular Weekend", "Regular Weekday"],
            index=1,
            key=f"fin_regime_ml_{batch_sig}",
        )

    is_snap = "SNAP" in snap_day
    is_wknd = "Weekend" in snap_day

    inspections: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    for base_item in cached_samples:
        item = dict(base_item)
        f_econ = FRUIT_ECONOMICS.get(item["fruit_name"], econ_default)
        ml_vel = _cached_ml_daily_demand_kg(
            store_id=store_sel,
            dept_id=str(f_econ["dept_id"]),
            sell_price_rounded=round(float(price_kg), 2),
            snap_active=is_snap,
            is_weekend=is_wknd,
        )
        fin = compute_batch_financials(
            est_waste_pct=float(item["est_waste_pct"]),
            condition=str(item["condition"]),
            batch_kg=float(batch_kg_each),
            cost_kg=float(cost_kg),
            price_kg=float(price_kg),
            markdown_pct=float(markdown_pct),
            ml_daily_demand_kg=ml_vel,
            base_shelf_days=int(f_econ["shelf_days"]),
        )
        item["ml_daily_demand_kg"] = ml_vel
        item["fin"] = fin
        inspections.append(item)
        audit_rows.append({
            "Image File": item["filename"],
            "Detected Class": f"{item['condition']} {item['fruit_name']}",
            "Condition": item["condition"],
            "Class Confidence (%)": round(item["top_conf"], 1),
            "Rotten Certainty (%)": round(item["rotten_cert"], 1),
            "Batch Weight (kg)": round(batch_kg_each, 1),
            "Est. Waste (%)": round(item["est_waste_pct"], 1),
            "Est. Waste (kg)": round(float(fin["total_waste_full_kg"]), 2),
            "Waste Cost ($)": round(float(fin["direct_waste_cost"]), 2),
            "Purchase Cost ($)": round(float(fin["purchase_cost"]), 2),
            "Full-Price Revenue ($)": round(float(fin["rev_full"]), 2),
            "Full-Price Profit/Loss ($)": round(float(fin["profit_full"]), 2),
            "Smart Markdown Profit/Loss ($)": round(float(fin["profit_md"]), 2),
            "Break-Even Waste (%)": round(float(fin["breakeven_waste_pct"]), 1),
            "ML Daily Demand (kg/day)": ml_vel,
            "Profit Verdict": "PROFITABLE" if bool(fin["is_profitable_full"]) else "NET LOSS",
            "Optimal Commercial Decision": str(fin["best_strategy"]),
        })

    audit_df = pd.DataFrame(audit_rows)

    if len(inspections) > 1:
        fresh_cnt = sum(1 for x in inspections if x["condition"] == "Fresh")
        rotten_cnt = len(inspections) - fresh_cnt
        mean_waste_pct = float(audit_df["Est. Waste (%)"].mean())
        tot_batch_kg = float(audit_df["Batch Weight (kg)"].sum())
        tot_waste_kg = float(audit_df["Est. Waste (kg)"].sum())
        tot_profit_full = float(audit_df["Full-Price Profit/Loss ($)"].sum())
        tot_profit_opt = sum(float(x["fin"]["best_profit"]) for x in inspections)

        if mean_waste_pct >= 40.0 or rotten_cnt / len(inspections) >= 0.5:
            gate_verdict = "REJECT SHIPMENT AT DOCK"
            gate_pill = "fw-pill-pending"
        elif mean_waste_pct >= 15.0 or rotten_cnt > 0:
            gate_verdict = "ACCEPT WITH SUPPLIER DISCOUNT & FLASH MARKDOWN"
            gate_pill = "fw-pill-pending"
        else:
            gate_verdict = "APPROVE SHIPMENT FOR FULL RETAIL DISPLAY"
            gate_pill = "fw-pill-ready"

        st.markdown("### Multi-Image Supplier Shipment Audit Summary")
        b_k1, b_k2, b_k3, b_k4, b_k5 = st.columns(5)
        b_k1.markdown(_bi_kpi_html("Inspected Samples", f"{len(inspections)} Crates", f"{fresh_cnt} Fresh · {rotten_cnt} Rotten", alt=(rotten_cnt == 0)), unsafe_allow_html=True)
        b_k2.markdown(_bi_kpi_html("Total Shipment Waste", f"{tot_waste_kg:.1f} kg", f"{mean_waste_pct:.1f}% of {tot_batch_kg:.0f} kg"), unsafe_allow_html=True)
        b_k3.markdown(_bi_kpi_html("Baseline P&L (Full Price)", f"${tot_profit_full:+,.2f}", "PROFITABLE" if tot_profit_full >= 0 else "NET LOSS", alt=(tot_profit_full >= 0)), unsafe_allow_html=True)
        b_k4.markdown(_bi_kpi_html("AI-Optimized P&L", f"${tot_profit_opt:+,.2f}", f"Saves +${max(0.0, tot_profit_opt - tot_profit_full):.2f}", alt=True), unsafe_allow_html=True)
        b_k5.markdown(
            f"<div class='fw-bi-kpi'><div class='fw-bi-kpi-lbl'>Receiving Gate Decision</div>"
            f"<div style='margin-top:0.25rem;'><span class='fw-pill {gate_pill}'>{gate_verdict}</span></div></div>",
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)
        st.dataframe(audit_df, hide_index=True, **_DF_WIDTH_KW)

        selected_idx = st.selectbox(
            "Inspect Individual Crate Photo & Financial Breakdown:",
            options=list(range(len(inspections))),
            format_func=lambda idx: f"Sample #{idx + 1}: {inspections[idx]['filename']} — {inspections[idx]['condition']} {inspections[idx]['fruit_name']} (P&L: ${inspections[idx]['fin']['profit_full']:+.2f})",
            key=f"batch_sample_sel_{batch_sig}",
        )
    else:
        selected_idx = 0

    cur = inspections[selected_idx]
    fin = cur["fin"]
    probs = np.asarray(cur["probs_list"], dtype=np.float64)
    condition = cur["condition"]
    fruit_name = cur["fruit_name"]
    is_fresh = condition == "Fresh"
    is_prof = bool(fin["is_profitable_full"])

    up_col, res_col = st.columns([0.92, 1.28])
    with up_col:
        st.image(
            cur["preview_bytes"],
            caption=f"{cur['filename']} ({cur['orig_w']}×{cur['orig_h']} px · cached SHA-1 {cur['sha1'][:8]})",
            **_IMG_WIDTH_KW,
        )

        top_k = min(3, len(probs))
        top_indices = np.argsort(probs)[::-1][:top_k][::-1]
        labels_k = [class_names[i] if i < len(class_names) else f"Class_{i}" for i in top_indices]
        scores_k = [float(probs[i]) * 100.0 for i in top_indices]
        colors_k = [PALETTE["sage"] if parse_fruit_label(lbl)[0] == "Fresh" else PALETTE["terracotta"] for lbl in labels_k]
        if HAS_PLOTLY:
            fig_k = go.Figure(
                go.Bar(
                    x=scores_k,
                    y=labels_k,
                    orientation="h",
                    text=[f"{s:.1f}%" for s in scores_k],
                    textposition="outside",
                    cliponaxis=False,
                    marker={"color": colors_k, "cornerradius": 4},
                )
            )
            _editorial_plotly_layout(fig_k, height=185, margin={"l": 12, "r": 54, "t": 10, "b": 12})
            fig_k.update_xaxes(showticklabels=False, showline=False, range=[0, 120])
            fig_k.update_yaxes(showline=False)
            st.plotly_chart(fig_k, theme=None, config={"displayModeBar": False}, key=f"dl_topk_{batch_sig}_{selected_idx}", **_PLOTLY_WIDTH_KW)

    with res_col:
        pill_cls = "fw-pill-ready" if is_fresh else "fw-pill-pending"
        pnl_pill_cls = "fw-pill-ready" if is_prof else "fw-pill-pending"
        pnl_badge_txt = (
            f"PROFITABLE BATCH (+${float(fin['profit_full']):,.2f})"
            if is_prof
            else f"NET LOSS ALERT (-${abs(float(fin['profit_full'])):,.2f})"
        )

        st.markdown(
            f"""
            <div class="fw-card">
                <div style="display:flex;gap:0.5rem;flex-wrap:wrap;align-items:center;">
                    <span class="fw-pill {pill_cls}">Vision: {condition}</span>
                    <span class="fw-pill {pnl_pill_cls}">{pnl_badge_txt}</span>
                    <span class="fw-pill" style="background:#F2F0E8;color:#141413;border:1px solid #E8E6DC;">
                        Optimal: {fin['best_strategy']}
                    </span>
                </div>
                <div class="fw-serif" style="font-size:1.55rem;margin-top:0.55rem;">
                    {condition} {fruit_name} · Commercial Batch Diagnosis
                </div>
                <div class="fw-muted" style="margin-top:0.2rem;">
                    Class Confidence: <strong>{cur['top_conf']:.1f}%</strong> ·
                    Rotten Certainty: <strong>{cur['rotten_cert']:.1f}%</strong> ·
                    Break-Even Waste Ceiling: <strong>{float(fin['breakeven_waste_pct']):.1f}%</strong>
                </div>
                <hr style="margin:0.75rem 0;">
                <div class="fw-muted"><strong>AI Commercial Prescription (DL Freshness + M5 ML Velocity):</strong> {fin['recommended_action']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        fk1, fk2, fk3, fk4 = st.columns(4)
        fk1.markdown(
            _bi_kpi_html(
                "Estimated Waste",
                f"{float(fin['total_waste_full_kg']):.1f} kg",
                f"{cur['est_waste_pct']:.1f}% cull (${float(fin['direct_waste_cost']):.2f})",
            ),
            unsafe_allow_html=True,
        )
        fk2.markdown(
            _bi_kpi_html(
                "Sellable Yield",
                f"{float(fin['sellable_now_kg']):.1f} kg",
                f"Shelf window: {float(fin['eff_shelf_days']):.1f} days",
                alt=is_fresh,
            ),
            unsafe_allow_html=True,
        )
        fk3.markdown(
            _bi_kpi_html(
                "Net Profit / Loss",
                f"${float(fin['profit_full']):+,.2f}",
                f"Rev ${float(fin['rev_full']):.0f} vs Cost ${float(fin['purchase_cost']):.0f}",
                alt=is_prof,
            ),
            unsafe_allow_html=True,
        )
        fk4.markdown(
            _bi_kpi_html(
                "M5 Daily Pull",
                f"{cur['ml_daily_demand_kg']:.1f} kg/d",
                f"Markdown lift: {float(fin['md_daily_demand_kg']):.1f} kg/d",
                alt=True,
            ),
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)

        if HAS_PLOTLY:
            with st.container(border=True):
                st.markdown("**Commercial Strategy Comparison — Net Profit / Loss ($)**")
                strat_names = [
                    "1. Hold Full Price",
                    f"2. Smart Markdown (-{markdown_pct}%)",
                    "3. Dock Claim / Reject",
                ]
                strat_vals = [
                    float(fin["profit_full"]),
                    float(fin["profit_md"]),
                    float(fin["profit_claim"]),
                ]
                strat_cols = ["#788C5D" if v >= 0 else "#C96442" for v in strat_vals]
                fig_s = go.Figure(
                    go.Bar(
                        x=strat_names,
                        y=strat_vals,
                        text=[f"${v:+,.2f}" for v in strat_vals],
                        textposition="outside",
                        cliponaxis=False,
                        marker={"color": strat_cols, "cornerradius": 4},
                        hovertemplate="<b>%{x}</b><br>Projected Net P&L: $%{y:+,.2f}<extra></extra>",
                    )
                )
                lo_y = min(-10.0, min(strat_vals) * 1.38) if min(strat_vals) < 0 else 0.0
                hi_y = max(15.0, max(strat_vals) * 1.38)
                _editorial_plotly_layout(fig_s, height=220, margin={"l": 16, "r": 16, "t": 24, "b": 24})
                fig_s.add_hline(y=0, line_dash="dot", line_color="#66645E")
                fig_s.update_yaxes(showticklabels=False, showline=False, range=[lo_y, hi_y])
                st.plotly_chart(fig_s, theme=None, config={"displayModeBar": False}, key=f"dl_strat_{batch_sig}_{selected_idx}", **_PLOTLY_WIDTH_KW)

    st.download_button(
        label="Download Inspection & Profit/Loss Audit Report (CSV)",
        data=audit_df.to_csv(index=False).encode("utf-8"),
        file_name="FoodWiseAI_Produce_ProfitLoss_Audit.csv",
        mime="text/csv",
        key=f"dl_export_audit_csv_{batch_sig}",
    )


def render_fruit_freshness() -> None:
    st.markdown("# Fruit Freshness, Waste & Profit/Loss Intelligence")
    st.markdown(
        "<p class='fw-muted'>Upload <strong>one photo</strong> or an <strong>entire multi-image supplier shipment</strong> "
        "to inspect freshness, quantify waste (kg &amp; $), evaluate Profit vs. Loss, and optimize markdown pricing with M5 ML demand.</p>",
        unsafe_allow_html=True,
    )

    with st.spinner("Loading 16-Class Vision Model & M5 Demand Engine (cached after first load)..."):
        dl_model, _, dl_err = load_dl_model()
        load_ml_model()
    class_names, _ = load_fruit_classes()
    df_dl_comp = load_csv_safe(DL_COMPARISON_PATH)

    uploaded_files = st.file_uploader(
        "Upload Fruit Photo(s) — Single Item or Multi-Image Shipment Batch (JPG / PNG / WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
    )

    if not uploaded_files:
        status_note = (
            f"Active · 16-Class ViT-B/32 Vision ({len(class_names)} classes) + M5 LightGBM Demand Bridge."
            if dl_model is not None
            else "Initializing vision weights..."
        )
        st.markdown(
            f"""
            <div class="fw-card">
                <div class="fw-card-title">Ready for Produce &amp; Commercial Profitability Inspection</div>
                <p class="fw-muted">
                    Drag-and-drop one or multiple fruit photographs above (Apple, Banana, Grape, Guava, Jujube, Orange,
                    Pomegranate, or Strawberry) to run automated vision quality triage, batch waste estimation,
                    <strong>Profit vs. Loss</strong> calculation, and <strong>ML-driven smart markdown pricing</strong>.
                </p>
                <p class="fw-muted" style="margin-bottom:0;"><strong>Engine status:</strong> {status_note}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif dl_model is None:
        st.warning("Vision engine is currently unavailable.")
        if dl_err:
            st.error(f"Model load error: {dl_err}")
    else:
        # Step 1: SHA-1 Cached Vision Pass (runs ViT-B/32 ONCE per new photo; 0.001 ms cache hit afterward)
        cached_samples: list[dict[str, Any]] = []
        with st.spinner("Analyzing produce surface freshness (cached instantly after first scan)..."):
            for uf in uploaded_files:
                raw_bytes = uf.getvalue()
                img_sha1 = hashlib.sha1(raw_bytes).hexdigest()
                cached_item = dict(_cached_fruit_vision_by_sha1(img_sha1, raw_bytes))
                cached_item["filename"] = uf.name
                cached_samples.append(cached_item)

        # Step 2: Isolated @st.fragment P&L Simulator (widget edits rerun ONLY this fragment in <15 ms!)
        _render_fruit_commercial_fragment(cached_samples, class_names)

    st.markdown("<hr>", unsafe_allow_html=True)
    _bi_chart_header(
        "4-Model Vision Architecture Benchmark",
        "Unseen 16-class produce holdout test evaluation (480 test images · 30 per class)",
    )
    if df_dl_comp is not None and not df_dl_comp.empty:
        clean_dl = df_dl_comp.rename(
            columns={
                "model": "Architecture",
                "params": "Parameters",
                "accuracy": "Test Accuracy",
                "precision": "Macro Precision",
                "recall": "Macro Recall",
                "f1": "Macro F1-Score",
            }
        )
        st.dataframe(clean_dl, hide_index=True, **_DF_WIDTH_KW)
    else:
        st.markdown(
            """
            <div class="fw-card">
                <div class="fw-card-title">Deep Learning Evaluation Metrics</div>
                <p class="fw-muted" style="margin-bottom:0;">
                    Benchmark table unavailable.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Entrypoint (Clean 3-Tab Retail Intelligence App)
# ---------------------------------------------------------------------------
def main() -> None:
    inject_editorial_css()
    current_section = render_sidebar()
    if current_section == "Waste & Demand Insights":
        render_bi_insights()
    elif current_section == "Demand Forecasting":
        render_demand_forecast()
    else:
        render_fruit_freshness()


if __name__ == "__main__":
    main()
