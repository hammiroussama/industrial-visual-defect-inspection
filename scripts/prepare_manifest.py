"""Validate original MVTec AD layout and freeze a normal-only calibration split.

Standard library only. Never moves source data or accesses a GPU.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path


def build(root, category, seed=42, fraction=0.2):
    if not 0 < fraction < 1:
        raise ValueError('Calibration fraction must be between 0 and 1')
    if Path(category).name != category or category in ('.', '..'):
        raise ValueError('Category must be a single directory name')
    base = root / category
    normal = sorted((base / 'train' / 'good').glob('*.png'))
    test = sorted((base / 'test').glob('*/*.png'))
    if len(normal) < 5 or not test:
        raise ValueError(f'Expected train/good/*.png and test/*/*.png in {base}')
    if not any(p.parent.name == 'good' for p in test) or not any(p.parent.name != 'good' for p in test):
        raise ValueError('Test set must contain normal and anomalous images')
    shuffled = normal.copy()
    random.Random(seed).shuffle(shuffled)
    count = max(1, min(len(normal) - 1, round(len(normal) * fraction)))
    calibration = set(shuffled[:count])
    rows = []
    for p in normal + test:
        is_train = p in normal
        anomalous = not is_train and p.parent.name != 'good'
        mask = base / 'ground_truth' / p.parent.name / (p.stem + '_mask.png') if anomalous else None
        if mask is not None and not mask.is_file():
            raise ValueError(f'Missing mask: {mask}')
        rows.append({
            'image': p.relative_to(root).as_posix(),
            'sha256': hashlib.sha256(p.read_bytes()).hexdigest(),
            'split': ('calibration' if p in calibration else 'fit') if is_train else 'test',
            'label': int(anomalous),
            'defect_type': p.parent.name,
            'mask': mask.relative_to(root).as_posix() if mask else None,
            'mask_sha256': hashlib.sha256(mask.read_bytes()).hexdigest() if mask else None,
        })
    return {'dataset': 'MVTec AD', 'category': category, 'split_seed': seed,
            'calibration_fraction': fraction, 'samples': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/mvtec_ad'))
    parser.add_argument('--category', default='bottle')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--calibration-fraction', type=float, default=0.2)
    parser.add_argument('--output', type=Path, default=Path('manifests/bottle_seed42.json'))
    args = parser.parse_args()
    manifest = build(args.root, args.category, args.seed, args.calibration_fraction)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as handle:
        json.dump(manifest, handle, indent=2)
        handle.write('\n')
    counts = {split: sum(r['split'] == split for r in manifest['samples'])
              for split in ('fit', 'calibration', 'test')}
    print(json.dumps(counts, indent=2))
    print(f'Saved {args.output}; existing manifests are never overwritten.')


if __name__ == '__main__':
    main()
