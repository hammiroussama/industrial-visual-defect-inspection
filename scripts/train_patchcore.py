"""Fit PatchCore on the manifest-approved normal training subset only."""

import argparse
import json
import os
import platform
from pathlib import Path

import anomalib
import lightning
import torch
from lightning import seed_everything

from anomalib_compat import patch_mvtec_split_enum


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/prepared/bottle_seed42"))
    parser.add_argument("--category", default="bottle")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--coreset-ratio", type=float, default=0.1)
    parser.add_argument("--num-neighbors", type=int, default=9)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/bottle_seed42_fullframe"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("artifacts/bottle_seed42/patchcore_fullframe.ckpt"),
    )
    args = parser.parse_args()

    if os.environ.get("CUDA_VISIBLE_DEVICES", "") == "":
        raise RuntimeError("No GPU exposed. Set CUDA_VISIBLE_DEVICES to one confirmed-free physical GPU.")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one visible CUDA GPU")

    patch_mvtec_split_enum()
    from anomalib.data import MVTecAD
    from anomalib.engine import Engine
    from anomalib.models import Patchcore

    seed_everything(args.seed, workers=True)
    torch.set_float32_matmul_precision("high")

    data = MVTecAD(
        root=args.data_root,
        category=args.category,
        train_batch_size=args.batch_size,
        eval_batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    data.prepare_data()
    data.setup()
    fit_count = len(data.train_data)
    calibration_count = len(data.test_data)
    if fit_count != 167 or calibration_count != 42:
        raise RuntimeError(
            f"Unexpected prepared split: fit={fit_count}, calibration={calibration_count}; "
            "expected 167 and 42 for bottle_seed42"
        )

    # Anomalib's default PatchCore preprocessor center-crops 256 px to 224 px.
    # Use a same-size crop so the declared full-frame protocol is respected.
    pre_processor = Patchcore.configure_pre_processor(
        image_size=(256, 256),
        center_crop_size=(256, 256),
    )
    model = Patchcore(
        backbone="wide_resnet50_2",
        layers=["layer2", "layer3"],
        coreset_sampling_ratio=args.coreset_ratio,
        num_neighbors=args.num_neighbors,
        pre_processor=pre_processor,
        post_processor=False,
        evaluator=False,
        visualizer=False,
    )
    engine = Engine(
        accelerator="gpu",
        devices=1,
        max_epochs=1,
        limit_val_batches=0,
        num_sanity_val_steps=0,
        logger=False,
        default_root_dir=args.run_dir,
        deterministic=True,
    )
    engine.fit(model=model, datamodule=data)

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    engine.trainer.save_checkpoint(args.checkpoint)
    metadata = {
        "status": "fit_complete_evaluation_pending",
        "category": args.category,
        "seed": args.seed,
        "fit_images": fit_count,
        "calibration_images": calibration_count,
        "checkpoint": str(args.checkpoint),
        "visible_gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "anomalib": anomalib.__version__,
        "lightning": lightning.__version__,
        "python": platform.python_version(),
        "coreset_sampling_ratio": args.coreset_ratio,
        "num_neighbors": args.num_neighbors,
        "preprocessing": {
            "resize": [256, 256],
            "center_crop": [256, 256],
            "effective_policy": "full-frame resize; no pixels removed by crop",
            "normalization": "ImageNet mean/std",
        },
    }
    metadata_path = args.checkpoint.with_suffix(".metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    print("PASS: fit completed using manifest-approved normal images only.")
    print("Evaluation has not been run.")


if __name__ == "__main__":
    main()
