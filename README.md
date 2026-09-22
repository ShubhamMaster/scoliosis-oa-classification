# OrthoScan AI

**Automatic X-ray-Based Early Detection and Classification of Scoliosis and Knee Osteoarthritis**

A unified two-branch deep learning system that grades spinal radiographs for scoliosis severity
(Cobb angle bands) and knee radiographs for osteoarthritis severity (Kellgren-Lawrence 0–4), with
Grad-CAM explanations, served through a FastAPI backend and a React clinical interface.

---

## Status: what is and is not trained

The complete pipeline — preprocessing, routing, classification, Cobb measurement, Grad-CAM,
reporting, storage and UI — is implemented and working end to end.

**There are no trained weights in this repository, and no dataset.** Until you train the branches
on real annotated radiographs:

- the classification heads are randomly initialised on top of ImageNet-pretrained trunks, so their
  grade output is effectively random;
- every API response carries `model.calibrated: false` and an explicit note;
- the UI shows a permanent, non-dismissible "Demonstration mode" banner.

One part *does* produce a genuine measurement without training: the **geometric Cobb angle
estimator** traces the spinal midline from the image itself. When the spine branch is
uncalibrated, the reported severity band is derived from that measured angle rather than from the
untrained classifier, and the report says so.

Train the branches with `backend/ml/train.py` (see below) to get real predictions.

---

## Repository layout

```
backend/                  FastAPI service + PyTorch models
  app/
    config.py             All runtime settings (env-overridable, SOA_ prefix)
    main.py               App factory, lifespan warmup, middleware
    database.py           SQLAlchemy engine/session (SQLite + WAL)
    models_db.py          ScanRecord ORM
    api/                  Route modules: health, meta, analyze, scans
    ml/
      grading.py          CLINICAL SOURCE OF TRUTH — Cobb bands + KL grades
      preprocess.py       OpenCV pipeline + image-quality metrics
      architectures.py    OrthoNet (transfer learning) + RegionRouter
      gradcam.py          Grad-CAM, heatmap blending, ROI extraction
      cobb.py             Cobb angle: geometric trace + model reconciliation
      registry.py         Loads/warms all three networks at startup
      inference.py        End-to-end scan orchestration
  ml/
    dataset.py            Class-per-directory loader + augmentation
    train.py              Two-phase transfer-learning training
    evaluate.py           Per-grade precision/recall/F1 + confusion matrix
  weights/                Trained checkpoints land here (gitignored)
  storage/                Uploads, heatmaps, SQLite DB (gitignored)

frontend/                 React + TypeScript + Vite
  src/
    theme/
      tokens.js           THEME SOURCE OF TRUTH — every colour, size, motion value
      theme.generated.css Auto-generated CSS variables (gitignored)
      index.ts            Typed token access + severity tone mapping
    styles/               reset, animations, utilities, app shell, components
    components/           Viewer, upload, gauges, feedback primitives
    pages/                Dashboard, Analyze, History, Model
    lib/                  Typed API client, formatting, shared types
  scripts/generate-theme.mjs   tokens.js -> CSS variables
```

---

## Quick start

### 1. Backend

```bash
cd backend
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

First start downloads the ImageNet backbone weights (cached afterwards). Once warm, startup is
under a second and the API is at <http://127.0.0.1:8000>, docs at `/docs`.

### 2. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173>. The dev server proxies `/api` to port 8000, so both run on one
origin.

---

## Theming: one file controls the entire interface

Everything visual is declared in **`frontend/src/theme/tokens.js`** — colours, the severity tone
ramps, typography scale, spacing, radii, shadows, animation durations and easings, breakpoints,
z-index layers and component geometry.

```
tokens.js  ->  scripts/generate-theme.mjs  ->  src/theme/theme.generated.css  ->  var(--...)
```

A Vite plugin regenerates the CSS whenever `tokens.js` changes, so edits are live in development
and guaranteed correct in the production build. **No stylesheet or component contains a literal
colour, size, radius, shadow or duration.** To re-theme the whole application, edit `tokens.js`
and save — nothing else changes.

Severity colours work the same way: components sit inside a `<ToneScope tone={...}>` and style
themselves with `var(--tone-solid)` / `var(--tone-surface)` / `var(--tone-text)`. Adding a grade
server-side, or re-mapping one to a different tone, needs no frontend change.

---

## Training

Arrange data as one directory per class, named with the codes from `app/ml/grading.py`:

```
backend/data/
  knee/
    train/{kl0,kl1,kl2,kl3,kl4}/*.png
    val/{kl0,kl1,kl2,kl3,kl4}/*.png
  spine/
    train/{normal,mild,moderate,severe}/*.png
    val/{normal,mild,moderate,severe}/*.png
    train/angles.csv      # optional: filename,angle_deg -> trains the Cobb regression head
  router/
    train/{spine,knee}/*.png
    val/{spine,knee}/*.png
```

```bash
cd backend
python ml/train.py --branch knee   --data data/knee   --epochs 30
python ml/train.py --branch spine  --data data/spine  --epochs 40
python ml/train.py --branch router --data data/router --epochs 10

python ml/evaluate.py --branch knee --data data/knee/test
```

Checkpoints are written to `backend/weights/` — restart the API and the branch reports
`calibrated: true`.

Training strategy: frozen-backbone warmup then full fine-tune with discriminative learning rates
and cosine decay; class imbalance handled with inverse-frequency loss weights *and* a balanced
sampler; regularised with label smoothing, dropout and early stopping on **balanced** accuracy
(mean per-class recall — the honest metric on skewed grade distributions).

---

## Performance

Measured on CPU (no GPU), 320×320 input, per scan:

| Stage                    | Time    |
| ------------------------ | ------- |
| Preprocessing            | ~11 ms  |
| Region routing           | ~0.1 ms |
| Classification (forward) | ~112 ms |
| Grad-CAM (backward)      | ~213 ms |
| Cobb measurement         | ~3 ms   |
| Overlay rendering        | ~10 ms  |
| Storage                  | ~15 ms  |
| **Total**                | **~365 ms** |

What keeps it fast:

- All three networks are loaded **and warmed** during application startup, so the first upload is
  no slower than the hundredth.
- Classification and Grad-CAM **share one forward pass** — the explanation costs only a backward
  pass, not a second full evaluation.
- Result images are returned inline as WebP data URIs, so the report paints with **zero**
  follow-up requests.
- Torch work runs in a threadpool so the event loop stays free; responses are gzipped.
- The frontend code-splits per route and preloads metadata once at startup.
- Disabling Grad-CAM (`explain=false`) drops a scan to ~130 ms.

There are no artificial delays anywhere in the UI. The progress indicator is removed the instant
the response resolves, and every stage timing shown to the user is measured server-side.

---

## API

| Method   | Path                            | Purpose                                  |
| -------- | ------------------------------- | ---------------------------------------- |
| `GET`    | `/api/health`                   | Liveness                                 |
| `GET`    | `/api/ready`                    | True only once models are warm           |
| `GET`    | `/api/meta/config`              | Upload limits, thresholds                |
| `GET`    | `/api/meta/scales`              | Full clinical grading scales             |
| `GET`    | `/api/meta/models`              | Loaded backbones, checkpoints, metrics   |
| `POST`   | `/api/analyze`                  | Analyse a radiograph                     |
| `GET`    | `/api/scans`                    | History list                             |
| `GET`    | `/api/scans/stats`              | Dashboard aggregates                     |
| `GET`    | `/api/scans/{id}`               | Stored report                            |
| `GET`    | `/api/scans/{id}/image/{kind}`  | Stored processed / heatmap image         |
| `GET`    | `/api/scans/{id}/report`        | Plain-text clinical report               |
| `DELETE` | `/api/scans/{id}`               | Delete a scan and its images             |

The frontend holds **no clinical constants**: grade labels, thresholds, angle ranges and severity
tones all arrive from `/api/meta/scales`.

---

## Accessibility

Keyboard-operable throughout, including the compare-wipe slider (arrow keys, shift for coarse
steps). Visible focus rings, skip link, ARIA roles and live regions on async results, and every
animation disabled under `prefers-reduced-motion`.

---

## Clinical disclaimer

This is computer-aided screening support and **not a diagnosis**. Every finding must be confirmed
by a qualified radiologist or orthopaedic clinician. Do not deploy against patient data without
appropriate validation, clinical governance and regulatory approval.

## References

- Cobb, J. R. *Outline for the Study of Scoliosis.* AAOS Instructional Course Lectures.
- Kellgren, J. H. & Lawrence, J. S. *Radiological assessment of osteo-arthrosis.*
- Selvaraju, R. R. et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based
  Localization.* ICCV 2017.
