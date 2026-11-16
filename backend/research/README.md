# Research / training workspace

Everything that produced the numbers in the paper *OrthoScan AI* lives here, so the deployed
system and its evidence stay together.

| Path | Purpose |
|---|---|
| `OrthoScan_Colab.ipynb` | One-click Colab (T4) notebook: downloads the three public datasets, builds splits, trains every experiment, saves results to Drive |
| `package_for_colab.py` | Builds `orthoscan_code.zip` (experiment scripts + the exact `app/` and `ml/` serving code) to upload to `MyDrive/OrthoScan/` |
| `code/prepare_*.py` | Dataset preparation: knee K1 (Chen 2018), spine S1 (JUST), spine S2 (Spinal-AI2024), router set |
| `code/train_classifier.py` | Paper training harness (fixed seeds, ablation switches, saved per-sample predictions) |
| `code/run_all.py`, `run_spine_just_cv.py` | Experiment orchestration (E1 knee backbones, E2 ablations, E3 spine 5-fold, E4 Cobb, E5 router) |
| `code/ensemble_and_stats.py`, `robustness_eval.py`, `gradcam_eval.py`, `latency_eval.py`, `cobb_geometric_eval.py` | Ensembles + McNemar/bootstrap, robustness, Grad-CAM plausibility, latency, geometric Cobb |
| `code/aggregate.py`, `make_figures.py`, `check_paper_numbers.py` | Tables, figures, and a check that every number in the paper matches the saved outputs |
| `EXPERIMENT_PLAN.md` | The pre-registered experimental plan |

`research/data/` and `research/results/` are created on first run and are gitignored
(`ORTHOSCAN_DATA_DIR` / `ORTHOSCAN_RESULTS_DIR` point the scripts at an existing folder).

## Knee v2: retraining for a better KL grade

| Path | Purpose |
|---|---|
| `OrthoScan_Colab_KneeV2.ipynb` | Colab notebook: six knee networks at 384 px (ConvNeXt-Tiny x3, ConvNeXt-Small, EfficientNetV2-S, DenseNet-121), about 4.5-5 h on a T4, resumable |
| `code/run_knee_v2.py` | The run plan and recipe (balanced sampler without loss weights, EMA, mixed precision, mirrored test-time averaging, checkpoint chosen on validation accuracy) |
| `code/select_knee_ensemble.py` | Builds the served ensemble by greedy selection on the **validation** split and reports the test split once |
| `make_knee_v2_notebook.py` | Regenerates the notebook |

Steps:

1. `python research/package_for_colab.py` and upload `research/orthoscan_code.zip` to `MyDrive/OrthoScan/`.
2. Open `OrthoScan_Colab_KneeV2.ipynb` in Colab (T4 GPU) and Run all.
3. Download `MyDrive/OrthoScan/results_knee_v2.zip` and unzip it so that
   `<results>/e11_knee_v2/<run>/report.json` exists next to the earlier runs.
4. `ORTHOSCAN_RESULTS_DIR=<results> python research/code/select_knee_ensemble.py`
5. `python scripts/install_weights.py --results <results>` (uses the selection automatically),
   then restart the API.

## From trained run to running API

```bash
# after downloading results_colab.zip from Drive and unzipping it to research/results/
python scripts/install_weights.py --results research/results
```

This converts the four runs the paper deploys (knee DenseNet-121 seed 0, spine ResNet-50 bands+angle,
spine-detection DenseNet-121 fold 0, MobileNetV3 router) into `weights/*.pt` with their input size,
test metrics and dataset provenance embedded, which the API then shows on the **Model** page.
