# Paper ↔ implementation check

Paper: *OrthoScan AI: A Unified, Interpretable Deep-Learning Pipeline for Scoliosis Severity and Knee
Osteoarthritis Grading from Plain Radiographs on Commodity CPUs* (`Reaserch Paper/FINAL_PAPER`).
Status: **Done** = implemented and exercised here; **By design** = paper itself says it is not served;
**Open** = needs something outside the code.

## System design (paper §III)

| Paper claim | Where | Status |
| --- | --- | --- |
| Preprocessing: 8/16-bit decode, Otsu border crop (2 % margin, <40 % guard), CLAHE 2.4 / 8×8, bilateral d=5 σ=45, letterbox | `app/ml/preprocess.py` | Done |
| MobileNetV3-small region router, low-confidence flag, clinician can force region | `architectures.RegionRouter`, `inference.route_region`, `region` form field | Done |
| OrthoNet head: dropout 0.3 → FC 512 + BN + ReLU → dropout 0.18 → linear; spine adds 256-unit Softplus angle head | `architectures.OrthoNet` | Done |
| Spine: 4 SRS Cobb bands (<10, 10–25, 25–40, ≥40) + angle regression | `grading.py`, trained `spine_scoliosis.pt` | Done |
| Geometric Cobb trace (40 bands, 4th-order fit, 10 % trim, confidence from residual); flags >12° disagreement at confidence ≥ 0.5 | `app/ml/cobb.py` | Done |
| Grad-CAM from the classification forward pass; overlay above 0.25 of peak, boxes above 0.55 | `gradcam.py`, `inference.analyse` | Done |
| Entropy + top-2 margin, quality metrics, per-stage timings, fixed disclaimer in every response | `inference.analyse` | Done |

## Trained networks (paper §V–VII) — now served

| Network | Checkpoint (`backend/weights/`) | Source run | Done |
| --- | --- | --- | --- |
| Knee DenseNet-121, 224 px | `knee_osteoarthritis.pt` | `e1_knee/densenet121_s0` | ✔ |
| Spine ResNet-50 bands + angle, 320 px | `spine_scoliosis.pt` | `e4_spinal_ai/resnet50_bands_angle` | ✔ |
| Spine detection DenseNet-121 (S1), 320 px | `spine_detection.pt` | `e3_spine_just/densenet121_fold0` | ✔ new `spine_detect` network |
| Router MobileNetV3-small, 224 px | `region_router.pt` | `e5_router/mobilenetv3` | ✔ |

Created by `scripts/install_weights.py`; each checkpoint carries input size, test metrics and dataset
provenance, shown on the **Model** page. Before this work the repo contained **no weights**, every
branch ran untrained, and all networks were forced to 320 px (the knee/router were trained at 224 px).

## Reported behaviour reproduced by the served pipeline

| Check | Paper | This repo (spot check) |
| --- | --- | --- |
| Router on knee test crops | 99.5 % | 40/40 routed to knee |
| Router on real spine films | 99.5 % | 25/25 routed to spine |
| Knee KL accuracy (single seed) | 0.626 | 0.600 on 40 random test crops; 0.70 on a 100-image class-balanced subset |
| Knee evaluation script | – | `python ml/evaluate.py --branch knee --data <split>` runs against the installed checkpoint |

Full-test-set numbers come from `research/code/` (`aggregate.py`, `ensemble_and_stats.py`,
`check_paper_numbers.py`) run on the Colab results; the serving path uses the identical modules.

## Database

| Requirement | Status |
| --- | --- |
| All persistence on PostgreSQL (`postgresql+psycopg`, JSONB report column, pooled + pre-ping) | Done — SQLite code removed; non-PostgreSQL URLs are rejected |
| Dashboard aggregates computed in SQL (`GROUP BY`) instead of loading every row | Done |
| `scripts/setup_postgres.py`, `docker-compose.yml`, `.env.example` | Done |
| `/api/ready` reflects database reachability | Done |
| Live verification against a running PostgreSQL | **Open** — needs the `postgres` admin password (see below) |

## Beyond the paper: input scope gate

The paper's router only chooses between spine and knee, so any other image was still graded. A
nearest-neighbour out-of-distribution gate (`app/ml/scope_gate.py`, fitted by
`scripts/fit_scope_gate.py`) now rejects such uploads with HTTP 422 before grading: 41/41
out-of-scope test images rejected, 99.5-99.7 % of held-out in-scope radiographs kept, and no
held-out radiograph graded by the wrong branch. Only one of the 41 is a radiograph of another body
part, so other anatomy is not yet measured.

## Beyond the paper: output levels

* The spine severity band is now derived from the regressed Cobb angle (86.6 % test accuracy)
  rather than the class head (76.7 %), which is what the paper's Table V and discussion recommend.
* Knee reports add the severity group (KL 0-1 merged; 81.4 %) and the OA-present decision
  (KL >= 2; 85.2 %) alongside the exact KL grade (67.6 %). These numbers are computed from the saved
  ENS-C test probabilities by `scripts/install_weights.py`; they are coarser tasks, not an
  improvement of the five-class result, and are not in the paper.
* Knee v2 retraining code (`research/OrthoScan_Colab_KneeV2.ipynb`) is ready but **not yet run**.

## Beyond the paper: second round (real-world robustness)

* **Markings.** The geometric trace of the paper is kept as the weights-free fallback, but the drawn
  midline now comes from a learned column locator (`spine_column.pt`; centreline error
  0.31 % of image width, centreline Cobb MAE 3.78° on held-out synthetic films). The paper's
  11.6° geometric-trace figure still describes `cobb.estimate_geometric`, which is unchanged.
* **Knee ensemble.** The served ensemble is no longer the paper's ENS-C but a validation-selected one
  over 15 networks (69.0 % exact KL on test against 67.6 %). `--paper-ensemble` restores ENS-C.
* **Refusals with reasons, describer, column check, knee-joint search, crop tool, plain-language
  explanation, report page** - none are in the paper. Web-image results: 425/425 out-of-scope
  images refused.
* The paper's knee branch input is now 384 px for the primary network; the paper states 224 px.

## Honest gaps

* **Ensembles (paper §VI-B):** ENS-C (all nine knee networks) is now **served** for knee scans.
  Paper: 0.676 accuracy offline. Served pipeline: 0.677 accuracy on 1650 graded test crops (6 of 1656 refused by the scope gate), 0.954 within one grade; the single network scores 0.627 on the same images. The paper's sentence that serving
  the ensemble multiplies classification latency by about nine still holds
  (median 892 ms classification here). ENS-A and ENS-B are not served.
* **Spine angle network is synthetic-data trained** (Spinal-AI2024). Every spine report now carries a
  note saying so; real-film evidence is the S1 detection network, shown beside it, with a
  disagreement flag when the two contradict each other.
* **Deployed S1 detector is fold 0** of the 5-fold CV (the fold used for the paper's Grad-CAM and
  robustness figures); pooled 5-fold figures are stored in the checkpoint metadata.
* The 19 demo scans in the old `storage/orthoscan.db` came from untrained networks and were not migrated.
