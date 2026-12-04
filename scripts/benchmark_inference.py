"""Benchmark batch-one PatchCore inference with synchronized CUDA timings."""

from __future__ import annotations

import argparse
import io
import json
import statistics
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch
from anomalib.data import PredictDataset
from anomalib.engine import Engine
from anomalib.models import Patchcore
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--image",
        type=Path,
        default=PROJECT_ROOT / "data/mvtec_ad/bottle/test/good/000.png",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "artifacts/bottle_seed42/patchcore_fullframe.ckpt",
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=PROJECT_ROOT / "artifacts/bottle_seed42/evaluation/metrics.json",
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "artifacts/bottle_seed42/latency_gpu.json",
    )
    return parser.parse_args()


def synchronize() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed(function):
    synchronize()
    start = time.perf_counter_ns()
    result = function()
    synchronize()
    return result, (time.perf_counter_ns() - start) / 1_000_000


def summarize(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "median_ms": float(np.median(array)),
        "p95_ms": float(np.percentile(array, 95)),
        "mean_ms": float(np.mean(array)),
        "stdev_ms": float(statistics.pstdev(values)),
    }


def unpack_prediction(prediction) -> tuple[float, np.ndarray]:
    score = float(prediction.pred_score.detach().cpu().reshape(-1)[0])
    anomaly_map = prediction.anomaly_map.detach().cpu().numpy()
    if anomaly_map.ndim == 4:
        anomaly_map = anomaly_map[0, 0]
    elif anomaly_map.ndim == 3:
        anomaly_map = anomaly_map[0]
    return score, anomaly_map.astype(np.float32)


def main() -> None:
    args = parse_args()
    if args.warmup < 1 or args.runs < 2:
        raise ValueError("Use at least one warmup and two measured runs.")
    for path in (args.image, args.checkpoint, args.metrics):
        if not path.is_file():
            raise FileNotFoundError(path)

    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    image_bytes = args.image.read_bytes()

    def load_model():
        loaded = Patchcore.load_from_checkpoint(
            args.checkpoint, map_location="cpu", weights_only=False
        )
        loaded.eval()
        return loaded

    model, load_ms = timed(load_model)
    accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    engine = Engine(
        accelerator=accelerator,
        devices=1,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    dataset = PredictDataset(path=args.image, image_size=(256, 256))

    def infer():
        batches = engine.predict(model=model, dataset=dataset, return_predictions=True)
        return unpack_prediction(batches[0])

    for _ in range(args.warmup):
        infer()

    decode_times: list[float] = []
    inference_times: list[float] = []
    render_times: list[float] = []
    total_times: list[float] = []
    final_score = 0.0

    for _ in range(args.runs):
        image, decode_ms = timed(lambda: Image.open(io.BytesIO(image_bytes)).convert("RGB"))
        (score, anomaly_map), inference_ms = timed(infer)

        def render():
            width, height = image.size
            tensor = torch.from_numpy(anomaly_map)[None, None]
            resized = torch.nn.functional.interpolate(
                tensor, size=(height, width), mode="bilinear", align_corners=False
            )[0, 0].numpy()
            vmin = float(metrics["heatmap_scale"]["vmin"])
            vmax = float(metrics["heatmap_scale"]["vmax"])
            scaled = np.clip((resized - vmin) / max(vmax - vmin, 1e-12), 0.0, 1.0)
            heat = (matplotlib.colormaps["inferno"](scaled)[..., :3] * 255).astype(np.uint8)
            return Image.blend(image, Image.fromarray(heat, mode="RGB"), alpha=0.45)

        _, render_ms = timed(render)
        decode_times.append(decode_ms)
        inference_times.append(inference_ms)
        render_times.append(render_ms)
        total_times.append(decode_ms + inference_ms + render_ms)
        final_score = score

    output = {
        "image": str(args.image.relative_to(PROJECT_ROOT)),
        "image_size": list(image.size),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "torch": torch.__version__,
        "warmup_runs": args.warmup,
        "measured_runs": args.runs,
        "batch_size": 1,
        "model_load_ms": load_ms,
        "decode": summarize(decode_times),
        "prediction_including_preprocessing": summarize(inference_times),
        "heatmap_render": summarize(render_times),
        "pipeline_total_excluding_model_load_and_browser": summarize(total_times),
        "score": final_score,
        "threshold": float(metrics["threshold"]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))
    print(f"PASS: latency report saved to {args.output}")


if __name__ == "__main__":
    main()
