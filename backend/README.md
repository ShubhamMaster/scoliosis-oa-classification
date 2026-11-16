# OrthoScan AI — Backend

FastAPI + PyTorch service for X-ray based scoliosis and knee osteoarthritis screening.

```bash
# CPU-only torch is much smaller; skip this line if you have CUDA.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

uvicorn app.main:app --port 8000          # docs at /docs
```

The first start downloads ImageNet backbone weights (cached by torch afterwards). Once cached,
startup — including loading and warming all three networks — takes under a second.

---

## Architecture

```
HTTP  ──►  routes_analyze  ──►  inference.analyse()
                                    │
     readable? ──► one film? ──► preprocess ──► scope gate + describer ──► router ──► (spine) column ──► branch classifier ──► Cobb ──► Grad-CAM ──► report
      (OpenCV)    (MobileNetV3)   (ResNet/DenseNet)  (geometric        (shared
                                                      + regression)     forward pass)
                                    │
                              PostgreSQL (SQLAlchemy)
```

### Diagnostic networks

| Network        | Default backbone | Input | Classes                                   | Extra head            |
| -------------- | ---------------- | ----- | ----------------------------------------- | --------------------- |
| `spine`        | ResNet-50        | 320   | 4 Cobb severity bands                     | Cobb angle regression |
| `knee`         | DenseNet-121     | 224   | 5 Kellgren-Lawrence grades                | none                  |
| `spine_detect` | DenseNet-121     | 320   | normal / scoliosis / spondylolisthesis    | none (optional)       |

`spine_detect` is trained on real radiographs and reported next to the Cobb bands (which are learned
from synthetic films); the report flags disagreement between the two. Each checkpoint stores its own
input size, so the pipeline letterboxes the radiograph once per distinct size.

Plus a MobileNetV3-Small **region router** that decides whether an upload is a spine or a knee, so
a clinician never has to declare it and a mismatched image is flagged rather than silently graded
by the wrong branch. Supported backbones: `resnet50`, `densenet121`, `efficientnet_b0`, `vgg16`.

### Clinical constants

`app/ml/grading.py` is the single source of truth for both scales — grade codes, labels, severity
tones, Cobb angle ranges, radiographic findings and recommendations. It is served verbatim at
`GET /api/meta/scales`, so the frontend never redeclares a clinical constant.

---

## Uncalibrated operation

If `weights/` contains no checkpoint for a branch, that branch still serves — on an
ImageNet-pretrained trunk with a randomly initialised head. In that state:

- `model.calibrated` is `false` in every response,
- an explicit note is attached to the report,
- the UI shows a permanent "Demonstration mode" banner.

For the spine branch there is a meaningful fallback: the **geometric Cobb estimator**
(`app/ml/cobb.py`) traces the spinal midline directly from the image and measures the maximum
tangent divergence. That is a genuine measurement requiring no training, so when the spine branch
is uncalibrated the reported severity band is derived from the measured angle
(`prediction.source == "cobb_angle"`) rather than from the untrained classifier. The classifier's
own distribution is still returned, clearly labelled.

When the branch *is* trained, the classifier's grade is reported and a disagreement between it and
the measured angle is surfaced as a note — never silently averaged away.

---

## Preprocessing

`app/ml/preprocess.py`, in order: decode (8/16-bit, colour or grayscale) → crop the collimator
border via Otsu + largest contour → CLAHE local contrast → bilateral edge-preserving denoise →
letterbox resize to 320×320 (never stretched — distortion would change joint-space width and curve
geometry) → per-image intensity standardisation → ImageNet normalisation.

It also returns no-reference quality metrics (variance-of-Laplacian sharpness, contrast,
brightness, clipping) and a 0–100 score, so a low-confidence result can be explained by image
quality rather than left unexplained.

---

## Explainability

`app/ml/gradcam.py` implements Grad-CAM directly against PyTorch hooks — no third-party package —
so heatmap resolution, normalisation and blending stay under our control.

Two implementation details worth knowing:

- **Shared forward pass.** `GradCAM.forward()` runs the model once with gradients enabled and the
  hooks capture activations during that same evaluation; `explain_captured()` then only
  backpropagates. This halved the cost of an explained scan (~1000 ms → ~365 ms on CPU).
- **In-place activations are disabled on the serving models.** A full backward hook on a conv
  block breaks if the next op rewrites its output buffer in place (`disable_inplace_activations`
  in `architectures.py`). Training keeps in-place ops for the memory saving.

The overlay is blended only above a saliency threshold, so untouched anatomy stays diagnostically
readable instead of being washed in blue.

---

## Performance

All three networks are loaded and warmed in the FastAPI lifespan handler, so the first upload is
no slower than the hundredth. Torch work runs in a threadpool; responses are gzipped; result
images are inlined as WebP data URIs so the client paints with no follow-up request.

Measured per scan on CPU at 320×320: preprocess ~11 ms, route ~0.1 ms, classify ~112 ms, Grad-CAM
~213 ms, Cobb ~3 ms, render ~10 ms, persist ~15 ms — **~365 ms total**, or ~130 ms with
`explain=false`. Every one of those figures is returned in `pipeline.timings_ms` and shown in the
UI, rather than asserted.

---

## Training

```bash
python ml/train.py --branch knee   --data data/knee   --epochs 30
python ml/train.py --branch spine  --data data/spine  --epochs 40 --backbone resnet50
python ml/train.py --branch router --data data/router --epochs 10

python ml/evaluate.py --branch knee --data data/knee/test
```

Layout: one directory per class under `train/` and `val/`, named with the codes from
`grading.py` (`kl0`…`kl4`, `normal`/`mild`/`moderate`/`severe`, `spine`/`knee`). An optional
`angles.csv` (`filename,angle_deg`) next to a spine split supervises the Cobb regression head —
files without an entry train on the classification loss only, so a partially annotated dataset
works.

Strategy: frozen-backbone warmup, then full fine-tune with discriminative learning rates and
cosine decay. Class imbalance is handled with inverse-frequency loss weights *and* a balanced
sampler. Regularisation: label smoothing, dropout, gradient clipping, early stopping on
**balanced** accuracy (mean per-class recall).

Augmentation is anatomy-aware: horizontal flips only for knees (bilaterally symmetric) and never
for spines (it would invert the curve direction and corrupt the label); no vertical flips; small
rotations/shifts for positioning variance; brightness/contrast jitter for exposure differences;
random erasing for markers and implants.

Checkpoints land in `weights/`. Restart the API to serve them.

---

## Configuration

Every setting lives in `app/config.py` and is overridable by environment variable or `.env` with
the `SOA_` prefix — see `.env.example`. Notable ones: `SOA_DEVICE` (`auto`/`cpu`/`cuda`),
`SOA_IMAGE_SIZE`, `SOA_GRADCAM_ENABLED`, `SOA_LOW_CONFIDENCE_THRESHOLD`,
`SOA_ROUTER_MIN_CONFIDENCE`, `SOA_MAX_UPLOAD_BYTES`, `SOA_CORS_ORIGINS`.

---

## Notes on storage

PostgreSQL only (`SOA_DATABASE_URL`, psycopg 3). Reports are stored as JSONB next to flattened,
indexed columns (region, grade, created_at) so filtering and the dashboard aggregates run inside the
database. The connection pool pre-pings, so a PostgreSQL restart does not fail requests. Base64
image payloads are stripped before the report is persisted: the images go to `storage/`, the JSONB
keeps the rest (including the `spine_screening` block). `GET /api/ready` returns `ready: false` if
the database is unreachable.
