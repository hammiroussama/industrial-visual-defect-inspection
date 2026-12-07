"""Calibrate and evaluate the fitted PatchCore model without test leakage."""

import argparse
import csv
import json
import os
import platform
from pathlib import Path

import anomalib
import lightning
import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.ndimage import label as connected_components
from scipy.integrate import trapezoid
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def quantile_higher(values: np.ndarray, q: float) -> float:
    return float(np.quantile(values, q, method="higher"))


def iter_predictions(prediction_batches):
    """Yield path, score, and map from Anomalib ImageBatch predictions."""
    for batch in prediction_batches:
        paths = list(batch.image_path)
        scores = batch.pred_score.detach().cpu().numpy().reshape(-1)
        maps = batch.anomaly_map.detach().cpu().numpy()
        if maps.ndim == 4 and maps.shape[1] == 1:
            maps = maps[:, 0]
        if len(paths) != len(scores) or len(paths) != len(maps):
            raise RuntimeError("Prediction batch fields have inconsistent lengths")
        for path, score, anomaly_map in zip(paths, scores, maps, strict=True):
            yield Path(path).resolve(), float(score), np.asarray(anomaly_map, dtype=np.float32)


def resize_map(anomaly_map: np.ndarray, height: int, width: int) -> np.ndarray:
    tensor = torch.from_numpy(anomaly_map)[None, None]
    resized = torch.nn.functional.interpolate(
        tensor,
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    )
    return resized[0, 0].numpy()


def normalized_aupro(
    maps: list[np.ndarray],
    masks: list[np.ndarray],
    fpr_limit: float = 0.30,
    points: int = 301,
) -> float:
    """Approximate region overlap AUC, normalized over FPR [0, fpr_limit]."""
    normal_scores = np.concatenate([m[~gt] for m, gt in zip(maps, masks, strict=True)])
    normal_scores.sort()
    region_scores = []
    for anomaly_map, mask in zip(maps, masks, strict=True):
        components, count = connected_components(mask)
        for index in range(1, count + 1):
            scores = np.sort(anomaly_map[components == index])
            if scores.size:
                region_scores.append(scores)
    if not region_scores:
        raise ValueError("AUPRO requires at least one anomalous region")

    requested_fpr = np.linspace(0.0, fpr_limit, points)
    thresholds = np.quantile(normal_scores, 1.0 - requested_fpr, method="higher")
    curve = [(0.0, 0.0)]
    normal_count = normal_scores.size
    for threshold in thresholds:
        normal_positive = normal_count - np.searchsorted(normal_scores, threshold, side="right")
        fpr = normal_positive / normal_count
        overlaps = [
            (scores.size - np.searchsorted(scores, threshold, side="right")) / scores.size
            for scores in region_scores
        ]
        curve.append((float(fpr), float(np.mean(overlaps))))

    # Collapse duplicate FPR values using the largest observed overlap.
    collapsed = {}
    for fpr, pro in curve:
        collapsed[fpr] = max(pro, collapsed.get(fpr, 0.0))
    xs = np.array(sorted(collapsed), dtype=np.float64)
    ys = np.array([collapsed[x] for x in xs], dtype=np.float64)
    if xs[-1] < fpr_limit:
        xs = np.append(xs, fpr_limit)
        ys = np.append(ys, ys[-1])
    elif xs[-1] > fpr_limit:
        y_limit = np.interp(fpr_limit, xs, ys)
        keep = xs < fpr_limit
        xs = np.append(xs[keep], fpr_limit)
        ys = np.append(ys[keep], y_limit)
    return float(trapezoid(ys, xs) / fpr_limit)


def save_panel(
    image_path: Path,
    anomaly_map: np.ndarray,
    output_path: Path,
    vmin: float,
    vmax: float,
    title: str,
) -> None:
    import matplotlib

    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    resized = resize_map(anomaly_map, height, width)
    scaled = np.clip((resized - vmin) / max(vmax - vmin, 1e-12), 0.0, 1.0)
    heat = (matplotlib.colormaps["inferno"](scaled)[..., :3] * 255).astype(np.uint8)
    heat_image = Image.fromarray(heat, mode="RGB")
    overlay = Image.blend(image, heat_image, alpha=0.45)
    title_height = 32
    panel = Image.new("RGB", (width * 3, height + title_height), "white")
    panel.paste(image, (0, title_height))
    panel.paste(heat_image, (width, title_height))
    panel.paste(overlay, (width * 2, title_height))
    ImageDraw.Draw(panel).text((8, 8), title, fill="black")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    panel.save(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("manifests/bottle_seed42.json"))
    parser.add_argument("--data-root", type=Path, default=Path("data/mvtec_ad"))
    parser.add_argument(
        "--calibration-dir",
        type=Path,
        default=Path("data/prepared/bottle_seed42/bottle/test/good"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("artifacts/bottle_seed42/patchcore_fullframe.ckpt"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/bottle_seed42/evaluation"))
    parser.add_argument("--model-seed", type=int, default=42)
    parser.add_argument("--threshold-quantile", type=float, default=0.99)
    args = parser.parse_args()

    if os.environ.get("CUDA_VISIBLE_DEVICES", "") == "":
        raise RuntimeError("Expose exactly one confirmed-free GPU with CUDA_VISIBLE_DEVICES")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one visible CUDA GPU")
    torch.set_float32_matmul_precision("high")

    from anomalib.data import PredictDataset
    from anomalib.engine import Engine
    from anomalib.models import Patchcore

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    fit_rows = [row for row in manifest["samples"] if row["split"] == "fit"]
    calibration_rows = [row for row in manifest["samples"] if row["split"] == "calibration"]
    test_rows = {row["image"]: row for row in manifest["samples"] if row["split"] == "test"}
    if not fit_rows or not calibration_rows or not test_rows:
        raise RuntimeError("Manifest fit, calibration, and test splits must all be non-empty")
    if any(row["label"] != 0 for row in fit_rows + calibration_rows):
        raise RuntimeError("Fit and calibration manifest rows must contain only normal images")

    model = Patchcore.load_from_checkpoint(args.checkpoint, map_location="cpu", weights_only=False)
    if model.post_processor is not None or model.evaluator is not None:
        raise RuntimeError("Checkpoint must have Anomalib post-processing and evaluator disabled")
    engine = Engine(accelerator="gpu", devices=1, logger=False)

    calibration_batches = engine.predict(
        model=model,
        dataset=PredictDataset(path=args.calibration_dir, image_size=(256, 256)),
        return_predictions=True,
    )
    calibration = list(iter_predictions(calibration_batches))
    if len(calibration) != len(calibration_rows):
        raise RuntimeError(
            f"Expected {len(calibration_rows)} calibration predictions, found {len(calibration)}"
        )
    calibration_scores = np.array([score for _, score, _ in calibration], dtype=np.float64)
    threshold = quantile_higher(calibration_scores, args.threshold_quantile)
    calibration_pixels = np.concatenate([anomaly_map.ravel() for _, _, anomaly_map in calibration])
    heatmap_vmin = float(np.quantile(calibration_pixels, 0.50))
    heatmap_vmax = float(np.quantile(calibration_pixels, 0.999, method="higher"))

    test_dir = args.data_root / manifest["category"] / "test"
    test_batches = engine.predict(
        model=model,
        dataset=PredictDataset(path=test_dir, image_size=(256, 256)),
        return_predictions=True,
    )
    raw_test = list(iter_predictions(test_batches))
    if len(raw_test) != len(test_rows):
        raise RuntimeError(f"Expected {len(test_rows)} test predictions, found {len(raw_test)}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = args.output_dir / "raw_maps"
    rows = []
    native_maps = []
    native_masks = []
    for absolute_path, score, anomaly_map in raw_test:
        relative = absolute_path.relative_to(args.data_root.resolve()).as_posix()
        if relative not in test_rows:
            raise RuntimeError(f"Prediction missing from manifest: {relative}")
        record = test_rows[relative]
        label = int(record["label"])
        with Image.open(absolute_path) as image:
            width, height = image.size
        native_map = resize_map(anomaly_map, height, width)
        if record["mask"] is None:
            mask = np.zeros((height, width), dtype=bool)
        else:
            mask_path = args.data_root / record["mask"]
            mask = np.asarray(Image.open(mask_path).convert("L")) > 0
            if mask.shape != native_map.shape:
                raise RuntimeError(f"Mask shape mismatch for {relative}")
        native_maps.append(native_map.astype(np.float32, copy=False))
        native_masks.append(mask)
        map_path = raw_dir / record["defect_type"] / f"{absolute_path.stem}.npz"
        map_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(map_path, anomaly_map=anomaly_map.astype(np.float32))
        rows.append({
            "image": relative,
            "label": label,
            "defect_type": record["defect_type"],
            "score": score,
            "threshold": threshold,
            "prediction": int(score > threshold),
            "raw_map": map_path.relative_to(args.output_dir).as_posix(),
        })

    y_true = np.array([row["label"] for row in rows], dtype=np.uint8)
    y_score = np.array([row["score"] for row in rows], dtype=np.float64)
    y_pred = np.array([row["prediction"] for row in rows], dtype=np.uint8)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    pixel_true = np.concatenate([mask.ravel() for mask in native_masks])
    pixel_score = np.concatenate([anomaly_map.ravel() for anomaly_map in native_maps])
    metrics = {
        "status": "evaluation_complete",
        "category": manifest["category"],
        "split_seed": manifest["split_seed"],
        "model_seed": args.model_seed,
        "fit_images": len(fit_rows),
        "calibration_images": len(calibration),
        "test_images": len(rows),
        "threshold": threshold,
        "threshold_rule": f"calibration normal score quantile q={args.threshold_quantile}, method=higher",
        "decision_rule": "anomaly when raw image score > threshold",
        "image_auroc": float(roc_auc_score(y_true, y_score)),
        "image_average_precision": float(average_precision_score(y_true, y_score)),
        "image_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "image_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "image_f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "image_false_positive_rate": float(fp / (fp + tn)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "pixel_auroc": float(roc_auc_score(pixel_true, pixel_score)),
        "pixel_average_precision": float(average_precision_score(pixel_true, pixel_score)),
        "pixel_aupro_fpr_0_30": normalized_aupro(native_maps, native_masks),
        "heatmap_scale": {
            "vmin": heatmap_vmin,
            "vmax": heatmap_vmax,
            "rule": "fixed across images from calibration pixels: q50 to q99.9 (higher)",
        },
        "checkpoint": str(args.checkpoint),
        "visible_gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "anomalib": anomalib.__version__,
        "lightning": lightning.__version__,
        "python": platform.python_version(),
    }

    with (args.output_dir / "calibration_scores.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image", "score"])
        writer.writeheader()
        for path, score, _ in calibration:
            writer.writerow({"image": str(path), "score": score})
    with (args.output_dir / "test_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    anomalous = sorted((row for row in rows if row["label"] == 1), key=lambda row: row["score"], reverse=True)
    normal = sorted((row for row in rows if row["label"] == 0), key=lambda row: row["score"], reverse=True)
    selected = anomalous[:3] + normal[:2] + anomalous[-1:]
    map_by_image = {row["image"]: anomaly_map for row, (_, _, anomaly_map) in zip(rows, raw_test, strict=True)}
    for index, row in enumerate(selected, start=1):
        title = (
            f"label={row['label']} prediction={row['prediction']} "
            f"score={row['score']:.4f} threshold={threshold:.4f}"
        )
        save_panel(
            args.data_root / row["image"],
            map_by_image[row["image"]],
            args.output_dir / "examples" / f"{index:02d}_{row['defect_type']}_{Path(row['image']).stem}.png",
            heatmap_vmin,
            heatmap_vmax,
            title,
        )

    print(json.dumps(metrics, indent=2))
    print(f"Saved evaluation artifacts to {args.output_dir}")


if __name__ == "__main__":
    main()
