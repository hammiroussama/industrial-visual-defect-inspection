# Industrial Visual Defect Inspection

An unsupervised inspection pipeline that learns normal product appearance, detects unusual bottle images, and localizes suspicious regions with heatmaps.

The project uses PatchCore with a frozen ImageNet Wide ResNet-50-2 backbone. Defect examples are never used to fit the memory bank or select the operating threshold.

## Results

Results below are for **MVTec AD `bottle`** with one fixed data split and three PatchCore fitting seeds. They are category-specific results, not full-benchmark averages. Variability is reported as the sample standard deviation across model seeds 42, 43, and 44.

| Metric | Three-seed mean ± std |
|---|---:|
| Image AUROC | 1.0000 ± 0.0000 |
| Image F1 at calibrated threshold | 0.9973 ± 0.0046 |
| Pixel AUROC | 0.985345 ± 0.000024 |
| Pixel average precision | 0.76879 ± 0.00034 |
| AUPRO, FPR ≤ 0.30 | 0.94079 ± 0.00065 |

The per-seed threshold results were TN 20, FP 0, FN 0, TP 63 for seeds 42 and 44, and TN 20, FP 0, FN 1, TP 62 for seed 43. Image ranking remained perfect in all three runs, while the calibrated operating point showed one false negative in seed 43.

The detailed seed-42 result used by the visual demo is:

| Metric | Result |
|---|---:|
| Image AUROC | 1.0000 |
| Image average precision | 1.0000 |
| Image precision / recall / F1 | 1.0000 / 1.0000 / 1.0000 |
| Image false-positive rate | 0.0000 |
| Confusion matrix | TN 20 · FP 0 · FN 0 · TP 63 |
| Pixel AUROC | 0.9853 |
| Pixel average precision | 0.7688 |
| AUPRO, FPR ≤ 0.30 | 0.9415 |

The same frozen protocol was then applied to **MVTec AD `hazelnut`, seed 42** using 313 fit normals, 78 calibration normals, and all 110 official test images:

| Metric | Hazelnut result |
|---|---:|
| Image AUROC | 1.0000 |
| Image average precision | 1.0000 |
| Image precision / recall / F1 | 1.0000 / 0.9714 / 0.9855 |
| Image false-positive rate | 0.0000 |
| Confusion matrix | TN 40 · FP 0 · FN 2 · TP 68 |
| Pixel AUROC | 0.9880 |
| Pixel average precision | 0.5680 |
| AUPRO, FPR ≤ 0.30 | 0.9500 |

Hazelnut preserves perfect image ranking, but its normal-only calibrated threshold misses two subtle defects. Its lower pixel average precision also shows that accurate defect boundaries are harder than whole-image detection.

The frozen image threshold is `39.6152`. It is the 99th percentile of 42 held-out normal calibration scores using NumPy's `higher` quantile method. With only 42 calibration samples this becomes a conservative order statistic; it is not a guaranteed 1% production false-alarm rate.

## Demo latency

Batch-one latency was measured on an NVIDIA GeForce RTX 4090 with PyTorch 2.6.0+cu124, using a 900×900 PNG, 10 warm-up runs, 50 measured runs, and CUDA synchronization around timed GPU work.

| Stage | Median | p95 |
|---|---:|---:|
| Image decoding | 19.5 ms | 20.4 ms |
| Anomalib prediction, including preprocessing | 2267.4 ms | 2525.8 ms |
| Heatmap resize, color mapping, and overlay | 23.9 ms | 29.6 ms |
| Local pipeline total | 2316.7 ms | 2578.8 ms |

Model loading takes 4.66 seconds once at application startup and is excluded from the pipeline total. Browser rendering and network transfer through the VS Code port tunnel are also excluded. The prediction figure measures the same high-level Anomalib `Engine.predict` path used by the demo, including its per-request framework overhead; it is not a pure backbone forward-pass benchmark.

## Data protocol

The original MVTec AD `bottle` category contains 209 normal training images and 83 official test images: 20 normal and 63 anomalous. The repository freezes this split:

```text
167 normal images → PatchCore memory bank
 42 normal images → threshold and heatmap-scale calibration
 83 official images → one-time final evaluation
```

The split manifest stores relative paths and SHA-256 hashes. Test defects and masks are not used for fitting or threshold selection. This holdout protocol differs from PatchCore comparisons that fit all 209 normal training images, so the numbers should not be compared without noting the protocol.

Preprocessing is fixed before evaluation: resize the full image to 256×256, preserve the complete frame, and apply ImageNet normalization. Anomaly maps are restored to original resolution with bilinear interpolation before pixel metrics are calculated.

## Reproduce the experiment

The commands below run on the Linux server inside the project folder. Select only a GPU that you are authorized to use and have confirmed is free.

```bash
cd /data/Amine/oussama/projects/industrial-visual-inspection
conda activate /ssd/Amine/conda_envs/industrial-inspection
```

Generate and validate the frozen manifest:

```bash
python scripts/prepare_manifest.py \
  --root data/mvtec_ad \
  --category bottle \
  --seed 42 \
  --output manifests/bottle_seed42.json

python scripts/prepare_split_view.py
```

Fit PatchCore on one visible GPU:

```bash
export CUDA_VISIBLE_DEVICES="2"
python scripts/train_patchcore.py 2>&1 | tee runs/bottle_seed42_fullframe/train.log
export CUDA_VISIBLE_DEVICES=""
```

Calibrate and evaluate:

```bash
export CUDA_VISIBLE_DEVICES="2"
python scripts/evaluate_patchcore.py 2>&1 | tee runs/bottle_seed42_fullframe/evaluation.log
export CUDA_VISIBLE_DEVICES=""
```

The evaluator saves `metrics.json`, calibration scores, per-image test predictions, compressed raw maps, and fixed-scale heatmap panels under `artifacts/bottle_seed42/evaluation/`.

## Visual demo

The demo applies the hazelnut model's calibrated threshold to a normal image and a cracked sample:

| Normal (`40.0286 < 49.8360`) | Suspicious (`59.7492 > 49.8360`) |
|---|---|
| ![Hazelnut normal prediction](docs/images/hazelnut-normal-demo.png) | ![Hazelnut defect prediction](docs/images/hazelnut-defect-demo.png) |

Install the demo dependency in the project environment:

```bash
python -m pip install -r requirements-demo.txt
```

Confirm the selected GPU is free, then start Streamlit on the server loopback interface:

```bash
export CUDA_VISIBLE_DEVICES="2"
streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

In VS Code Remote SSH, open the **Ports** panel, forward remote port `8501`, and open the forwarded local address. Choose `Bottle` or `Hazelnut` in the sidebar, then upload an image from that product category. The selected model does not identify the product category: feeding a hazelnut to the bottle model is an out-of-category input and its score should not be interpreted as a bottle defect result. The demo displays the original image, fixed-scale heatmap, overlay, raw anomaly score, frozen category-specific threshold, and normal/suspicious decision. The score is a feature-space distance, not a probability.

Stop the demo with `Ctrl+C`, then hide the GPU again:

```bash
export CUDA_VISIBLE_DEVICES=""
```

## Repository layout

```text
app.py                         Streamlit inspection demo
configs/baseline.json          frozen baseline design
manifests/                     hashed data split
scripts/prepare_manifest.py    dataset validation and split creation
scripts/prepare_split_view.py  non-destructive fit/calibration view
scripts/anomalib_compat.py     pinned Anomalib split compatibility fix
scripts/train_patchcore.py     memory-bank fitting
scripts/evaluate_patchcore.py  calibration, metrics, maps, and panels
scripts/benchmark_inference.py synchronized batch-one latency benchmark
scripts/summarize_seeds.py     aggregate repeated-seed results
```

Dataset files, checkpoints, raw maps, runs, and environment-specific artifacts are excluded from Git.

## Limitations

- The reported experiment covers one MVTec category and one fitted seed. The `bottle` category is comparatively easy; perfect image classification does not imply perfect industrial performance.
- Pixel average precision is lower than image AUROC because precise defect boundaries remain harder than whole-image ranking.
- New product geometry, camera position, lighting, background, and resolution can shift scores. Category mismatch is not explicitly detected.
- The calibration set is small. A real deployment needs site-specific normal data, acceptance criteria, monitoring, and periodic recalibration.
- Heatmaps identify regions unlike the fitted normal memory bank; they do not explain a physical root cause.
- MVTec AD is licensed CC BY-NC-SA 4.0. Download it from the official source and do not commit or redistribute the raw dataset through this repository.

## Next experiments

Add `cable` and `hazelnut` using the same protocol before claiming broader product coverage. Profile the high-level prediction path and replace avoidable per-request framework setup with a persistent inference runtime while preserving identical scores and maps.

## References

- [MVTec AD dataset and license](https://www.mvtec.com/research-teaching/datasets/mvtec-ad)
- [PatchCore: Towards Total Recall in Industrial Anomaly Detection](https://arxiv.org/abs/2106.08265)
- [Anomalib](https://github.com/open-edge-platform/anomalib)
