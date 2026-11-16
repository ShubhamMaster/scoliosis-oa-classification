# Scoliosis / Knee OA — Experiment Plan (v1, 2026-10-15)

Rule: nothing goes in the paper unless a script in `03_experiments/code/` produced it and the raw
output is in `03_experiments/results/`. All training runs log their config, seed and history.

## Contribution to defend

1. A **unified two-branch screening pipeline** (region router → spine or knee branch) with
   clinically aligned outputs: Cobb-angle severity band + angle estimate for the spine, KL grade
   for the knee, and Grad-CAM explanations — served end-to-end on CPU (<0.4 s/scan).
2. A **weights-free geometric Cobb estimator** (midline trace + polynomial fit + max tangent
   divergence) used both as a fallback and as a disagreement check against the CNN regression
   head; evaluated against ground-truth Cobb angles.
3. An honest **CPU-feasible transfer-learning recipe** (two-phase fine-tune, class-weighted loss +
   balanced sampler, label smoothing, early stopping on balanced accuracy) with per-grade
   reporting, calibration and robustness to image-quality degradation.

## Datasets

| ID | Data | Source / licence | Use |
|---|---|---|---|
| K1 | Knee OA KL 0–4, 8,260 PA knee crops 224×224, split 5,778/826/1,656 | Chen 2018, Mendeley DOI 10.17632/56rmx5bjcr.1, CC BY 4.0 (from OAI). Full zip 7.17 GB (includes detection data); only `ClsKLData/kneeKL224` is needed | knee branch train/val/test; comparable to published baselines (Chen 2019: 69.7 %; Pi 2023: 76.9 %) |
| S1 | Spine X-rays: 338 subjects — normal 71, spondylolisthesis 79, scoliosis 188; original size + 224² | JUST / King Abdullah Univ. Hospital, Mendeley DOI 10.17632/xkt857dsxk.1, CC BY 4.0, 69 MB | scoliosis *detection* (real images) |
| S2 | Spinal-AI2024: 20,000 synthetic AP spine X-rays with 3 Cobb angles each (16k train / 4k test) | CurvNet (Pattern Recognition 2025; arXiv 2411.12604), GitHub, licence not stated | Cobb regression + severity bands; evaluation of the geometric estimator |
| S0 | AASCE 2019 (609 real AP X-rays, 68 landmarks, 3 Cobb angles) | SpineWeb Dataset 16 — **site down** (checked 2026-10-15) | preferred for Cobb; use only if obtained |
| R1 | Router set: spine images from S1/S2 vs knee images from K1 | derived | region router |

## Experiments

| # | Question | Method | Metrics | Output |
|---|---|---|---|---|
| E1 | Knee KL grading accuracy vs. published baselines | DenseNet-121 / ResNet-50 / EfficientNet-B0 transfer learning at 224 px on K1, fixed split; 3 seeds | accuracy, balanced accuracy, macro-F1, quadratic-weighted κ, per-grade P/R/F1, confusion matrix, ECE | `results/e1_knee_*.json`, Table, Fig |
| E2 | Does the imbalance recipe help? (ablation) | weighted CE + balanced sampler vs plain CE; label smoothing on/off | balanced accuracy, KL4 recall | `results/e2_ablation.json` |
| E3 | Scoliosis detection on real images | 3-class (normal / scoliosis / spondylolisthesis) and binary scoliosis-vs-rest on S1, 5-fold CV (small data) | accuracy, balanced acc, AUC, sensitivity for scoliosis | `results/e3_spine_detect.json` |
| E4 | Cobb angle estimation | CNN regression head (ResNet-50) trained on S2-train; geometric estimator (no training); evaluate both on S2-test (and S0 if obtained) | MAE, CMAE, within-5°, severity-band accuracy, Bland–Altman | `results/e4_cobb.json`, Fig |
| E5 | Region router | MobileNetV3-small on R1 | accuracy, confusion | `results/e5_router.json` |
| E6 | Robustness to image quality | JPEG QF 30–90, Gaussian noise, blur, ±15 % brightness on K1-test & S2-test | accuracy drop per degradation | `results/e6_robustness.csv`, Fig |
| E7 | Explanation sanity | Grad-CAM energy inside the joint-space / spine ROI vs outside (ROI from simple heuristics / S2 landmarks if available) | pointing-game hit rate | `results/e7_gradcam.json`, Fig |
| E8 | Serving latency on CPU | end-to-end API timing per stage, 100 scans | ms per stage | `results/e8_latency.csv`, Table |

## Compute

12-core CPU, no GPU. Budget: 224 px input, batch 32, DenseNet-121 ≈ 20–30 min/epoch on K1-train →
15–20 epochs ≈ 6–8 h per run in the background. ResNet-50 / EfficientNet-B0 similar or faster.
S1 and S2 subsets are small. If a GPU (Kaggle/Colab) becomes available the same scripts run there.

## Open decisions
- Download permission: K1 (7.17 GB), S1 (69 MB), S2 (git clone, size TBD).
- Try to obtain S0 (AASCE) by emailing the dataset authors / Grand Challenge organisers.
- Target venue (page limit decides which of E1–E8 go in the main text).
