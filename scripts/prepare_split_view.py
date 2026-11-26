"""Create a non-destructive MVTec-style view from the frozen manifest.

The view contains only fit normals under train/good and calibration normals
under test/good. Source images are never copied, moved, or changed.
"""

import argparse
import json
import os
from collections import Counter
from pathlib import Path


def link_files(manifest_path: Path, data_root: Path, output_root: Path) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    category = manifest["category"]
    rows = manifest["samples"]
    target_category = output_root / category

    if target_category.exists():
        raise FileExistsError(
            f"Refusing to overwrite {target_category}. Remove it manually only "
            "after verifying the path, or choose another --output-root."
        )

    fit = [row for row in rows if row["split"] == "fit"]
    calibration = [row for row in rows if row["split"] == "calibration"]
    if not fit or not calibration:
        raise ValueError("Manifest must contain non-empty fit and calibration splits")
    if any(row["label"] != 0 for row in fit + calibration):
        raise ValueError("Fit and calibration splits must contain only normal images")

    destinations = {
        "fit": target_category / "train" / "good",
        "calibration": target_category / "test" / "good",
    }
    for destination in destinations.values():
        destination.mkdir(parents=True, exist_ok=False)

    for split, selected in (("fit", fit), ("calibration", calibration)):
        destination = destinations[split]
        for row in selected:
            source = (data_root / row["image"]).resolve(strict=True)
            link = destination / source.name
            if link.exists() or link.is_symlink():
                raise FileExistsError(f"Duplicate destination: {link}")
            link.symlink_to(source)

    summary = {
        "manifest": str(manifest_path.resolve()),
        "data_root": str(data_root.resolve()),
        "category": category,
        "counts": dict(Counter(row["split"] for row in rows)),
        "view_counts": {"fit": len(fit), "calibration": len(calibration)},
        "link_type": "symbolic",
    }
    metadata = output_root / "split_view.json"
    metadata.write_text(json.dumps(summary, indent=2) + os.linesep, encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("manifests/bottle_seed42.json"))
    parser.add_argument("--data-root", type=Path, default=Path("data/mvtec_ad"))
    parser.add_argument("--output-root", type=Path, default=Path("data/prepared/bottle_seed42"))
    args = parser.parse_args()
    summary = link_files(args.manifest, args.data_root, args.output_root)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
