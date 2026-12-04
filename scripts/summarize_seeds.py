"""Aggregate fixed-split evaluation metrics across PatchCore fitting seeds."""

import json
import statistics
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUTS = {
    42: PROJECT_ROOT / "artifacts/bottle_seed42/evaluation/metrics.json",
    43: PROJECT_ROOT / "artifacts/bottle_model_seed43/evaluation/metrics.json",
    44: PROJECT_ROOT / "artifacts/bottle_model_seed44/evaluation/metrics.json",
}
OUTPUT = PROJECT_ROOT / "artifacts/bottle_multi_seed_summary.json"
METRICS = {
    "image_auroc": "image_auroc",
    "image_f1": "image_f1",
    "pixel_auroc": "pixel_auroc",
    "pixel_average_precision": "pixel_average_precision",
    "pixel_aupro_fpr_0_30": "pixel_aupro_fpr_0_30",
}


def main() -> None:
    runs = []
    for seed, path in INPUTS.items():
        data = json.loads(path.read_text(encoding="utf-8"))
        if int(data.get("split_seed", 42)) != 42:
            raise ValueError(f"Unexpected split seed in {path}")
        if seed != 42 and int(data["model_seed"]) != seed:
            raise ValueError(f"Unexpected model seed in {path}")
        runs.append({"model_seed": seed, **data})

    aggregate = {}
    for output_name, source_name in METRICS.items():
        values = [float(run[source_name]) for run in runs]
        aggregate[output_name] = {
            "mean": statistics.mean(values),
            "sample_std": statistics.stdev(values),
            "values": values,
        }

    summary = {
        "category": "bottle",
        "split_seed": 42,
        "model_seeds": sorted(INPUTS),
        "num_runs": len(runs),
        "standard_deviation": "sample",
        "metrics": aggregate,
        "confusion_matrices": {
            str(run["model_seed"]): run["confusion_matrix"] for run in runs
        },
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"PASS: multi-seed summary saved to {OUTPUT}")


if __name__ == "__main__":
    main()
