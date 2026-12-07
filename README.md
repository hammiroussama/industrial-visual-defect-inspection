# Industrial Visual Defect Inspection

I built this project to explore a common manufacturing problem: detecting defects when examples of faulty products are limited or unavailable. Instead of training a conventional classifier on good and defective samples, the system learns what a normal product looks like and flags images that differ from that reference.

The project uses **PatchCore** with a frozen ImageNet-pretrained Wide ResNet-50-2 backbone. It supports the MVTec AD `bottle` and `hazelnut` categories, produces an image-level anomaly score, and localizes suspicious regions with a heatmap.

## What I built

- A normal-only PatchCore training pipeline.
- A reproducible fit/calibration split stored in hashed manifests.
- Threshold calibration using held-out normal images only.
- Image-level and pixel-level evaluation on the untouched official test sets.
- Repeated-seed evaluation for the bottle model.
- A Streamlit demo with category-specific models, thresholds, and heatmap scales.
- A synchronized batch-one latency benchmark.

Defective test images and segmentation masks are never used to fit the memory bank or choose the decision threshold.

## Demo

The example below uses the hazelnut model. The normal sample remains below the calibrated threshold, while the cracked sample is flagged and highlighted.

| Normal (`40.0286 < 49.8360`) | Suspicious (`59.7492 > 49.8360`) |
|---|---|
| ![Hazelnut normal prediction](docs/images/hazelnut-normal-demo.png) | ![Hazelnut defect prediction](docs/images/hazelnut-defect-demo.png) |

The anomaly score is a feature-space distance, not a probability. Heatmaps show where the image differs most from the fitted normal memory bank; they do not identify the physical cause of a defect.

## How it works

1. A frozen Wide ResNet-50-2 extracts intermediate features from normal training images.
2. PatchCore keeps a representative coreset of normal patch embeddings in a memory bank.
3. At inference time, image patches are compared with their nearest normal neighbors.
4. Patch distances produce a spatial anomaly map and an image-level score.
5. A category-specific threshold, estimated from held-out normal images, converts the score into a normal or suspicious decision.

All images are resized to 256×256 without removing pixels through a center crop. The resulting anomaly maps are resized back to the original image resolution before pixel metrics are calculated.

## Results

### Bottle: repeated-seed stability

I kept the data split fixed and fitted PatchCore with model seeds 42, 43, and 44. The table reports the mean and sample standard deviation across those three runs.

| Metric | Mean ± std |
|---|---:|
| Image AUROC | **1.0000 ± 0.0000** |
| Image F1 at the calibrated threshold | **0.9973 ± 0.0046** |
| Pixel AUROC | **0.985345 ± 0.000024** |
| Pixel average precision | **0.76879 ± 0.00034** |
| AUPRO, FPR ≤ 0.30 | **0.94079 ± 0.00065** |

Seeds 42 and 44 classified all 83 test images correctly. Seed 43 produced one false negative. The image ranking remained perfect in all three runs, but the thresholded result shows the small operating-point variation that a single run would hide.

The visual demo uses the seed-42 bottle model with a threshold of `39.6152`.

### Hazelnut: seed 42

| Metric | Result |
|---|---:|
| Image AUROC | **1.0000** |
| Image average precision | **1.0000** |
| Image precision / recall / F1 | **1.0000 / 0.9714 / 0.9855** |
| Confusion matrix | **TN 40 · FP 0 · FN 2 · TP 68** |
| Pixel AUROC | **0.9880** |
| Pixel average precision | **0.5680** |
| AUPRO, FPR ≤ 0.30 | **0.9500** |

The hazelnut model also ranks normal and defective images perfectly, but its calibrated threshold (`49.8360`) misses two subtle defects. Pixel average precision is lower than pixel AUROC because precise defect boundaries are harder than whole-image ranking.

These are category-specific MVTec AD results, not full-dataset benchmark averages.

## Evaluation protocol

I split only the original normal training images. The official test sets remain untouched until final evaluation.

| Category | Fit normals | Calibration normals | Official test images |
|---|---:|---:|---:|
| Bottle | 167 | 42 | 83 |
| Hazelnut | 313 | 78 | 110 |

The manifests record relative paths and SHA-256 hashes. This makes it possible to verify that later runs use the same images. The operating threshold is the 99th percentile of held-out normal scores using NumPy's `higher` quantile method. The heatmap color scale is also fixed from calibration images, so colors remain comparable between inputs from the same category.

This protocol deliberately reserves 20% of the normal training set for calibration. It therefore differs from PatchCore evaluations that fit on every available normal training image.

## Latency

I measured the same high-level prediction path used by the Streamlit demo on an NVIDIA GeForce RTX 4090 with PyTorch 2.6.0+cu124. The benchmark used one 900×900 PNG, 10 warm-up runs, 50 measured runs, and CUDA synchronization.

| Stage | Median | p95 |
|---|---:|---:|
| Image decoding | 19.5 ms | 20.4 ms |
| Prediction, including preprocessing | 2267.4 ms | 2525.8 ms |
| Heatmap rendering and overlay | 23.9 ms | 29.6 ms |
| Local pipeline total | **2316.7 ms** | **2578.8 ms** |

Model loading takes 4.66 seconds once at startup and is excluded from the pipeline total. Browser rendering and network transfer are also excluded. The prediction measurement includes Anomalib `Engine.predict` framework overhead, so it should not be interpreted as a pure backbone forward-pass benchmark.

## Running the project

The project was tested with Python 3.11, PyTorch 2.6.0+cu124, Anomalib 2.0.0, and Lightning 2.6.6. A CUDA-capable GPU is recommended for fitting and evaluation.

Clone the repository and enter it:

```bash
git clone https://github.com/hammiroussama/industrial-visual-defect-inspection.git
cd industrial-visual-defect-inspection
```

Create the Conda environment, then install the tested CUDA build and project dependencies. If your system uses a different CUDA setup, choose the matching PyTorch build from the official PyTorch installer.

```bash
conda env create -f environment.yml
conda activate industrial-inspection

python -m pip install \
  torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu124

python -m pip install \
  "anomalib[core,vlm]==2.0.0" \
  openvino==2024.6.0 requests python-dotenv

python -m pip install -r requirements-demo.txt
```

Download the required MVTec AD categories from the [official dataset page](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) and extract them into this structure:

```text
data/mvtec_ad/
├── bottle/
└── hazelnut/
```

Raw datasets and trained checkpoints are intentionally excluded from Git.

### Reproduce the bottle experiment

Create and validate the frozen split:

```bash
python scripts/prepare_manifest.py \
  --root data/mvtec_ad \
  --category bottle \
  --seed 42 \
  --output manifests/bottle_seed42.json

python scripts/prepare_split_view.py \
  --manifest manifests/bottle_seed42.json \
  --data-root data/mvtec_ad \
  --output-root data/prepared/bottle_seed42
```

After confirming that the selected GPU is free, fit and evaluate the model:

```bash
export CUDA_VISIBLE_DEVICES="0"

python scripts/train_patchcore.py \
  --category bottle \
  --seed 42 \
  --data-root data/prepared/bottle_seed42 \
  --run-dir runs/bottle_seed42_fullframe \
  --checkpoint artifacts/bottle_seed42/patchcore_fullframe.ckpt

python scripts/evaluate_patchcore.py \
  --model-seed 42 \
  --manifest manifests/bottle_seed42.json \
  --data-root data/mvtec_ad \
  --calibration-dir data/prepared/bottle_seed42/bottle/test/good \
  --checkpoint artifacts/bottle_seed42/patchcore_fullframe.ckpt \
  --output-dir artifacts/bottle_seed42/evaluation

export CUDA_VISIBLE_DEVICES=""
```

The same commands work for hazelnut by changing the category and output paths. The evaluator saves metrics, calibration scores, per-image predictions, compressed anomaly maps, and fixed-scale example panels.

### Start the demo

Once the bottle and hazelnut checkpoints and evaluation files are present:

```bash
export CUDA_VISIBLE_DEVICES="0"
streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Choose the matching product category in the sidebar before uploading an image. The application does not identify the product type automatically. An image evaluated with the wrong category model is out of distribution, and its score should not be interpreted as a defect result.

Stop Streamlit with `Ctrl+C`, then release the GPU:

```bash
export CUDA_VISIBLE_DEVICES=""
```

## Repository structure

```text
app.py                         Streamlit inspection demo
configs/baseline.json          baseline experiment configuration
manifests/                     hashed data splits
scripts/prepare_manifest.py    dataset validation and split creation
scripts/prepare_split_view.py  non-destructive fit/calibration view
scripts/anomalib_compat.py     Anomalib 2.0 split compatibility fix
scripts/train_patchcore.py     PatchCore memory-bank fitting
scripts/evaluate_patchcore.py  calibration, evaluation, maps, and panels
scripts/benchmark_inference.py synchronized batch-one latency benchmark
scripts/summarize_seeds.py     repeated-seed result aggregation
docs/images/                   README demo screenshots
```

## Limitations

- The evaluation covers two MVTec AD object categories. It does not establish performance across different products, cameras, factories, or lighting conditions.
- The calibration sets are small. Their 99th-percentile thresholds are conservative order statistics, not guaranteed production false-alarm rates.
- Category selection is manual. The application does not reject an image from an unsupported product category.
- Heatmaps indicate feature-space differences from normal examples; they do not provide a physical root-cause explanation.
- The demo favors clarity over serving efficiency. Most measured latency comes from the high-level Anomalib prediction path.
- MVTec AD is released under CC BY-NC-SA 4.0. The raw dataset is not redistributed in this repository.

## What I would improve next

- Replace avoidable per-request framework setup with a persistent inference runtime and verify score/map parity.
- Add a third, more challenging category such as `cable`.
- Evaluate robustness under controlled lighting, pose, and camera shifts.
- Add explicit out-of-category detection before running a category-specific inspector.

## References

- [MVTec AD dataset and license](https://www.mvtec.com/research-teaching/datasets/mvtec-ad)
- [PatchCore: Towards Total Recall in Industrial Anomaly Detection](https://arxiv.org/abs/2106.08265)
- [Anomalib](https://github.com/open-edge-platform/anomalib)
