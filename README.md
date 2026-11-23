# Industrial Visual Defect Inspection

Detect unusual product images and highlight suspicious regions using normal-only learning.

**Status:** preparation scaffold. Dataset not downloaded, model not fitted, metrics not measured, demo not implemented. The project guide was unavailable during preparation; scope is provisional.

## Portfolio scope

Start with `bottle` from the original **MVTec AD**. Extend the frozen pipeline to `cable` and `hazelnut`, then optionally all 15 categories. Report subset results as subset results. The dataset supplies normal training images, normal and anomalous test images, and defect masks. It is available under CC BY-NC-SA 4.0; keep dataset files out of Git and follow attribution and redistribution terms.

Use **PatchCore**: a frozen ImageNet feature extractor, a representative memory bank of normal patch features, and nearest-neighbor anomaly scoring. It provides image scores and spatial maps without training a segmentation network on defect labels. Planned implementation: Anomalib, with a pinned compatible dependency set after inspecting the server. The configuration is a design record, not an executable trainer.

Sources: [MVTec AD and license](https://www.mvtec.com/research-teaching/datasets/mvtec-ad), [PatchCore paper](https://arxiv.org/abs/2106.08265), [Anomalib PatchCore reference](https://anomalib.readthedocs.io/en/lib-v2.7.1/markdown/guides/reference/models/image/patchcore.html).

## Evaluation contract

1. Split the official normal training images once into 80% fit / 20% calibration, seed 42. Save relative filenames and SHA-256 hashes. Fit the memory bank using only the fit portion. Calibration images must not enter the memory bank. Keep the complete official test set untouched.
2. Fix preprocessing before testing: full-image resize to 256 x 256, ImageNet normalization, no crop or augmentation. Restore maps to original image size with bilinear interpolation; evaluate against original binary masks. Missing masks for anomalous images are errors; normal images use zero masks.
3. Set the image decision threshold from the 99th percentile of calibration normal scores (`method='higher'`); predict anomaly when score exceeds it. This is a nominal target, not a guaranteed 1% false-alarm rate, especially on small calibration sets. Do not optimize F1 or thresholds on test labels. Keep raw scores for ranking metrics.
4. Report image AUROC and average precision; precision, recall, F1, false-positive rate, and confusion matrix at the frozen threshold. Report pixel AUROC and pixel average precision over all test pixels per category. Add normalized AUPRO over FPR [0, 0.30] using a documented implementation in a later milestone. Never average per-image AUROCs with undefined single-class targets.
5. Repeat model fitting with seeds 42, 43, 44 while keeping the split fixed. Report per-category mean and standard deviation and an unweighted category macro-average. Do not pool raw scores across categories. These repeats quantify fitting randomness, not uncertainty from dataset sampling.
6. Save config, split manifest, code commit, package lock, backbone weight identity/hash, hardware details, memory-bank size, raw per-image scores and labels, raw maps, and metrics. Measure batch-one latency with stated warm-up, device, input size and timing boundary; synchronize CUDA if used later. Separate model inference from decoding and UI latency.

Holding back normal calibration images differs from protocols using all normal training images. Explain this when discussing published results. No published score is a result of this repository.

## Windows laptop: transfer the scaffold

Extract the supplied ZIP. In PowerShell, replace the SSH alias with the same host alias used by VS Code. The source directory below is the prepared local folder; change it if you extracted elsewhere.

```powershell
$ServerAlias = 'YOUR_VSCODE_SSH_ALIAS'
$Source = 'C:\Users\ASUS\Documents\Codex\2026-11-22\let-s-build-project-2-industrial\outputs\industrial-visual-inspection'
scp -r $Source "${ServerAlias}:/data/Amine/oussama/projects/"
```

First verify in the server terminal that the destination `industrial-visual-inspection` does not already exist. If it does, inspect it before copying, to avoid merging into unrelated work.

## Linux server: isolated CPU-only preparation

Run these commands in the **VS Code Remote SSH terminal**, not Windows PowerShell. No command stops a process, changes GPU settings, or modifies global Git configuration.

```bash
cd /data/Amine/oussama/projects/industrial-visual-inspection
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
conda env list
```

If `industrial-inspection` already exists, use a new name such as `industrial-inspection-p2` in creation and activation. Do not update an unrelated environment.

```bash
conda env create -f environment.yml
conda activate industrial-inspection
conda env config vars set CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
conda deactivate
conda activate industrial-inspection
python --version
python -c 'import os; assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""; print("GPU access disabled for preparation")'
git init -b main
git config --local user.name "Hammir Oussama"
git config --local user.email "306704886+hammiroussama@users.noreply.github.com"
git config --local --get user.name
git config --local --get user.email
mkdir -p data/mvtec_ad artifacts runs manifests
```

For a new environment name, use `conda env create -n industrial-inspection-p2 -f environment.yml` instead. The email contains a literal `@`, without a backslash.

Download the original MVTec AD `bottle` archive from the official page, using the current download link. Extract so these paths exist:

```text
data/mvtec_ad/bottle/train/good/*.png
data/mvtec_ad/bottle/test/good/*.png
data/mvtec_ad/bottle/test/<defect>/*.png
data/mvtec_ad/bottle/ground_truth/<defect>/*_mask.png
```

Then run the lightweight preparation:

```bash
python scripts/prepare_manifest.py --root data/mvtec_ad --category bottle
conda env export --no-builds > artifacts/environment-preparation.yml
python -m pip freeze > artifacts/requirements-preparation.txt
git add README.md .gitignore environment.yml configs scripts manifests
git commit -m "Set up industrial inspection project and evaluation protocol"
```

The preparation environment intentionally contains no ML framework. Record Python, OS, available RAM/disk and `nvidia-smi` output before choosing the training dependencies. `nvidia-smi` only observes GPUs; do not kill or alter any job. Keep GPU 1 untouched. CPU preparation also shares RAM and disk with the running study, so avoid full-dataset extraction or model fitting during this phase.

## Next implementation milestones

1. Read the project guide, inspect server compatibility, and pin/install ML dependencies inside this environment only. Save the resolved Linux lock and verify imports.
2. Implement a manifest-backed loader and PatchCore runner. Explicitly prevent framework defaults from using test images for calibration, postprocessing or threshold selection. First smoke test a tiny normal-only subset on CPU; do not start a full fit while resources are unconfirmed.
3. Implement frozen-threshold evaluation and metric tests, save per-image predictions and maps, then run the agreed seeds. Check masks, score direction, original-size alignment, and deterministic reruns.
4. Build a local Streamlit demo using the saved checkpoint: product category, image input, original image, heatmap overlay, score, threshold and normal/suspicious decision. Bind to `127.0.0.1` on the server and forward the port through VS Code. Fix the heatmap color scale from calibration data; per-image scaling can make normal images look defective. Scores are not probabilities. No fitting in the demo.
5. Add measured results, latency, representative successes and failures, screenshots with dataset attribution, reproducible commands, and limitations to this README. Include small defects, lighting changes and category mismatch as failure modes to examine. Publish code and permitted examples, not raw datasets or large checkpoints.

## Results

Pending. This project currently provides setup and a reproducible data manifest, not a trained inspection system.
