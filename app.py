"""Streamlit demo for the calibrated bottle PatchCore model."""

import json
import tempfile
from pathlib import Path

import matplotlib
import numpy as np
import streamlit as st
import torch
from PIL import Image

from anomalib.data import PredictDataset
from anomalib.engine import Engine
from anomalib.models import Patchcore


PROJECT_ROOT = Path(__file__).resolve().parent
CATEGORIES = {
    "Bottle": {
        "name": "bottle",
        "checkpoint": PROJECT_ROOT / "artifacts/bottle_seed42/patchcore_fullframe.ckpt",
        "metrics": PROJECT_ROOT / "artifacts/bottle_seed42/evaluation/metrics.json",
    },
    "Hazelnut": {
        "name": "hazelnut",
        "checkpoint": PROJECT_ROOT
        / "artifacts/hazelnut_model_seed42/patchcore_fullframe.ckpt",
        "metrics": PROJECT_ROOT / "artifacts/hazelnut_model_seed42/evaluation/metrics.json",
    },
}


@st.cache_resource(show_spinner="Loading PatchCore memory bank…")
def load_runtime(category_label: str):
    config = CATEGORIES[category_label]
    metrics = json.loads(config["metrics"].read_text(encoding="utf-8"))
    model = Patchcore.load_from_checkpoint(
        config["checkpoint"], map_location="cpu", weights_only=False
    )
    model.eval()
    accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    engine = Engine(accelerator=accelerator, devices=1, logger=False)
    return metrics, model, engine, accelerator


def resize_map(anomaly_map: np.ndarray, height: int, width: int) -> np.ndarray:
    tensor = torch.from_numpy(anomaly_map)[None, None]
    resized = torch.nn.functional.interpolate(
        tensor, size=(height, width), mode="bilinear", align_corners=False
    )
    return resized[0, 0].numpy()


def predict(image_bytes: bytes, suffix: str, model, engine):
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
        handle.write(image_bytes)
        temporary_path = Path(handle.name)
    try:
        dataset = PredictDataset(path=temporary_path, image_size=(256, 256))
        batches = engine.predict(model=model, dataset=dataset, return_predictions=True)
        prediction = batches[0]
        score = float(prediction.pred_score.detach().cpu().reshape(-1)[0])
        anomaly_map = prediction.anomaly_map.detach().cpu().numpy()
        if anomaly_map.ndim == 3:
            anomaly_map = anomaly_map[0]
        elif anomaly_map.ndim == 4:
            anomaly_map = anomaly_map[0, 0]
        return score, anomaly_map.astype(np.float32)
    finally:
        temporary_path.unlink(missing_ok=True)


def main() -> None:
    st.set_page_config(page_title="Industrial Defect Inspector", page_icon="🔍", layout="wide")
    st.title("Industrial Visual Defect Inspector")
    st.caption("PatchCore · MVTec AD · normal-only fitting")

    with st.sidebar:
        category_label = st.selectbox("Product category", list(CATEGORIES))
    config = CATEGORIES[category_label]

    if not config["checkpoint"].is_file() or not config["metrics"].is_file():
        st.error("Model artifacts are missing. Fit and evaluate the model before starting the demo.")
        st.stop()

    metrics, model, engine, accelerator = load_runtime(category_label)
    threshold = float(metrics["threshold"])
    vmin = float(metrics["heatmap_scale"]["vmin"])
    vmax = float(metrics["heatmap_scale"]["vmax"])

    with st.sidebar:
        st.header("Model")
        st.write(f"Category: **{config['name']}**")
        st.write(f"Runtime: **{accelerator.upper()}**")
        st.write(f"Decision threshold: **{threshold:.4f}**")
        opacity = st.slider("Heatmap opacity", 0.10, 0.80, 0.45, 0.05)
        st.info("The anomaly score is a distance, not a probability.")

    uploaded = st.file_uploader(
        f"Upload a {config['name']} image", type=["png", "jpg", "jpeg", "bmp"]
    )
    if uploaded is None:
        st.write("Upload one image to receive an anomaly score and localized heatmap.")
        st.stop()

    image_bytes = uploaded.getvalue()
    try:
        image = Image.open(uploaded).convert("RGB")
        image.load()
    except Exception as error:
        st.error(f"Could not decode this image: {error}")
        st.stop()

    with st.spinner("Inspecting image…"):
        score, raw_map = predict(image_bytes, Path(uploaded.name).suffix or ".png", model, engine)

    width, height = image.size
    anomaly_map = resize_map(raw_map, height, width)
    scaled = np.clip((anomaly_map - vmin) / max(vmax - vmin, 1e-12), 0.0, 1.0)
    heat = (matplotlib.colormaps["inferno"](scaled)[..., :3] * 255).astype(np.uint8)
    heat_image = Image.fromarray(heat, mode="RGB")
    overlay = Image.blend(image, heat_image, alpha=opacity)
    suspicious = score > threshold

    left, right = st.columns([1, 2])
    with left:
        st.metric("Anomaly score", f"{score:.4f}", f"threshold {threshold:.4f}", delta_color="off")
        if suspicious:
            st.error("Suspicious — inspect the highlighted regions")
        else:
            st.success("Normal — score is below the calibrated threshold")
        st.write(f"Input size: {width} × {height}")
    with right:
        st.write("The heatmap scale is fixed from normal calibration images.")

    original_col, heat_col, overlay_col = st.columns(3)
    original_col.image(image, caption="Original", use_container_width=True)
    heat_col.image(heat_image, caption="Anomaly heatmap", use_container_width=True)
    overlay_col.image(overlay, caption="Overlay", use_container_width=True)

    with st.expander("Evaluation context"):
        st.write(
            f"{category_label} test AUROC: {metrics['image_auroc']:.4f} · "
            f"Pixel AUROC: {metrics['pixel_auroc']:.4f} · "
            f"AUPRO: {metrics['pixel_aupro_fpr_0_30']:.4f}"
        )
        st.write(
            f"The threshold was fixed from {metrics['calibration_images']} held-out normal "
            f"images. Results apply to the MVTec AD {config['name']} category and do not "
            "establish performance on unrelated products."
        )


if __name__ == "__main__":
    main()
