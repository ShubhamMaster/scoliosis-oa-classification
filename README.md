# OrthoScan AI

**Automatic X-ray-Based Early Detection and Classification of Scoliosis and Knee Osteoarthritis**

A unified two-branch deep learning system that grades spinal radiographs for scoliosis severity
(Cobb angle bands) and knee radiographs for osteoarthritis severity (Kellgren-Lawrence 0–4), with
Grad-CAM explanations, served through a FastAPI backend and a React clinical interface.

---

## Status

Everything in the paper is implemented and served with trained networks, and the system now also
decides *whether an upload can be graded at all* and explains itself when it cannot.

| Component | What it is | Held-out result |
| --- | --- | --- |
| `knee` | Validation-selected ensemble: 3 networks soft-voted | exact KL 69.0 %, severity group 81.5 %, OA present/absent 85.6 % |
| `spine` | ResNet-50, 4 Cobb bands + Cobb angle (synthetic training data) | angle MAE 2.62°, band from angle 86.6 % |
| `spine_detect` | DenseNet-121: normal / scoliosis / spondylolisthesis (real films) | pooled 5-fold accuracy 95.9 % |
| `router` | MobileNetV3-small: spine vs knee | 99.5 % |
| `spine_column` | MobileNetV3 + FPN: locates the vertebral column, draws the markings | centreline within 0.31 % of image width, column found in 100.0 % of test films |
| scope gate | nearest-neighbour check against 4,338 reference radiographs | see "Refusing what cannot be graded" |
| describer | names what a refused upload is (13 kinds) | 89.9 % cross-validated on 484 web images |

Scans, reports and statistics are stored in **PostgreSQL**. See
[`PAPER_COMPLIANCE.md`](PAPER_COMPLIANCE.md) for a claim-by-claim check against the paper.

---

## What each output is worth (held-out accuracy)

The system reports several outputs per scan. They are not equally reliable, and every report says
so in plain words. All figures are on test images never used for training or model selection.

| Output | Held-out accuracy | Test set |
| --- | --- | --- |
| Body region (spine vs knee) | 99.5 % | 398 router test images |
| Spine: normal / scoliosis / spondylolisthesis | 95.9 % | 338 real radiographs, 5-fold |
| Spine: Cobb severity band, read from the predicted angle | 86.6 % | 4,000 synthetic radiographs |
| Spine: Cobb angle | mean error 2.6° | 4,000 synthetic radiographs |
| Knee: osteoarthritis present or absent (KL ≥ 2) | 85.6 % | 1,656 knee radiographs |
| Knee: severity group (no definite OA / mild / moderate / severe) | 81.5 % | 1,656 knee radiographs |
| Knee: KL grade within one grade | 94.1 % | 1,656 knee radiographs |
| Knee: exact KL grade 0-4 | 69.0 % | 1,656 knee radiographs |

* **Spine band from the angle.** The severity band is read off the regressed Cobb angle rather
  than the separate classification head (86.6 % vs 76.7 % on test; chosen on validation).
* **Knee severity group and OA decision.** KL 0 and KL 1 ("doubtful") are both "no definite
  osteoarthritis"; radiographic OA is conventionally KL ≥ 2. These are coarser questions than the
  five-way grade, not a better answer to the same question.
* **Exact KL grade.** Expert readers disagree on adjacent grades and the best published result on
  this dataset split is 76.9 %. Nobody can honestly promise 80 % here.

---

## Knee ensemble

Fifteen knee networks have been trained: the paper's nine (224 px) and six stronger ones from
`research/OrthoScan_Colab_KneeV2.ipynb` (384 px; ConvNeXt, EfficientNetV2, DenseNet; weight EMA,
mirrored test-time averaging). `research/code/select_knee_ensemble.py` chooses which to serve by
greedy forward selection on the **validation** split and evaluates the test split once:

| Served ensemble | Networks | Exact KL | Within one grade | Severity group | OA present/absent |
| --- | --- | --- | --- | --- | --- |
| Validation-selected ensemble (current) | 3 | 69.0 % | 94.1 % | 81.5 % | 85.6 % |
| Paper ENS-C (`install_weights.py --paper-ensemble`) | 9 | 67.6 % | 95.4 % | 81.4 % | 85.2 % |
| Paper single DenseNet-121 | 1 | 62.6 % | 93.7 % | 78.4 % | 82.7 % |

Members: `e11_knee_v2/densenet121_384_s0`, `e2_knee_ablation/densenet121_plain`, `e11_knee_v2/efficientnet_v2_s_384_s0`. Through the live pipeline on every
fifth test image (331 graded of 332): exact 68.6 %, within one grade
93.7 %, severity group 82.5 %, OA 87.3 %; median scan
1167 ms without and 1699 ms with Grad-CAM on this CPU (measured while other jobs were running).
`SOA_KNEE_ENSEMBLE_ENABLED=false` serves the single primary network.

---

## Spine markings: a learned spinal-column locator

The dashed midline used to come from a brightness-based trace that the heart shadow, the pelvis
or a white film border easily pulled off the spine, and it was drawn in the wrong place because
the overlay was scaled to the viewer frame instead of the image. Both are fixed:

* `app/ml/spine_column.py` - a small segmentation network trained on the per-vertebra outlines of
  Spinal-AI2024 (`ml/train_spine_column.py`, about an hour on a CPU) finds the vertebral column.
  The shaded band, the centreline and the apex marker are read off its mask. On 1000 held-out
  test films: Dice 0.9272, centreline error 0.99 px at 320 px (0.31 % of the width),
  98.2 % of vertebrae covered. Its centreline also gives an independent Cobb estimate
  (MAE 3.78° against 11.6° for the geometric trace) that is cross-checked against the regression
  network; a large disagreement is reported.
* It was trained on synthetic films and visibly transfers to real ones, but that transfer is
  checked by eye, not measured: no real radiographs with vertebra outlines were available.
* **No spinal column, no spine measurement.** If the locator cannot find a column the scan is
  refused as `spine_not_visible` (`SOA_REQUIRE_SPINE_COLUMN`).
* The viewer draws everything inside a canvas that is exactly the square working image, so
  markings cannot drift from the anatomy at any screen size, and it shows the radiograph in its
  own aspect ratio instead of a letterboxed square.

---

## Refusing what cannot be graded - and saying why

A classifier always answers, so every upload passes several independent checks before grading:

```
upload -> readable? -> one radiograph? -> scope gate -> describer second opinion
       -> region router -> (spine) column found? -> grade -> report
```

| Reason returned | When | What the user is told |
| --- | --- | --- |
| `unreadable` | too small, blank, nearly black or washed out | which of these, and to upload the original |
| `multiple_images` | several radiographs side by side | upload one view; each usable part is offered as a one-click crop |
| `not_radiograph` | photo, document, chart, screenshot | "This looks like an ordinary photograph, not an X-ray" |
| `other_modality` | MRI or CT | plain X-rays only |
| `other_body_part` | hand, chest, foot, skull, pelvis, shoulder, dental ... | "This looks like a hand or wrist X-ray" |
| `unsupported_view` | side-view spine | scoliosis is measured on a front view |
| `unclear_radiograph` | looks like a spine/knee film but unlike the training data | cropped / rotated / annotated / low resolution |
| `spine_not_visible` | routed to spine but no column can be found | upload a clear front view, neck to pelvis |
| `choose_knee` | a film showing both knees | "Analyse the knee on the left / right of the picture" |
| `region_mismatch`, `region_uncertain` | region selector contradicts the image, or spine vs knee is unclear | pick the right region |

Refusals are HTTP 422 with `code: "unsupported_image"`, a `title`, a `message`, the `detected`
image kind and any `suggestions`; nothing is graded or stored.

**Real knee films rarely look like the training crops** (a tight square around one joint): most
show both knees. `app/ml/crop_suggestions.py` slides a window over the film and lets the scope gate
say which windows look like the knee crops the network knows. One knee found: it is cropped and
analysed automatically, with a note. Two knees: the user picks one. The upload page also has a
manual **Crop** tool for anything else.

### Measured on real-world images

`scripts/fetch_web_testset.py` downloads freely licensed images from Wikimedia Commons by category;
every folder was reviewed by eye and mislabelled files removed. None of these images were used to
train the gate, the router, the grading networks or the column locator.
`scripts/evaluate_web_testset.py` runs the full pipeline over them:

| Out-of-scope category | Images | Refused | Wrongly graded |
| --- | --- | --- | --- |
| Ordinary photographs | 117 | 117 | 0 |
| Documents, charts, screenshots | 55 | 55 | 0 |
| MRI / CT images | 53 | 53 | 0 |
| Side-view spine X-rays | 37 | 37 | 0 |
| Dental X-rays | 28 | 28 | 0 |
| Hand / wrist X-rays | 27 | 27 | 0 |
| Foot / ankle X-rays | 25 | 25 | 0 |
| Pelvis / hip X-rays | 24 | 24 | 0 |
| Chest X-rays | 23 | 23 | 0 |
| Shoulder / elbow X-rays | 22 | 22 | 0 |
| Skull X-rays | 14 | 14 | 0 |
| **Total** | **425** | **425** | **0** |

With the scope gate alone (before the describer second opinion and the column check were added)
the same kind of test let 15 of 184 other-body-part X-rays through as "spine"; an early 41-image
test that showed 41/41 was simply too easy.

In scope:

* **Front-view spine X-rays from the web** (23): 12 graded as spine; 5 refused: unclear_radiograph; 3 refused: multiple_images; 2 refused: unsupported_anatomy; 1 refused: region_uncertain. Refusals are mostly
  lumbar-only films: the networks were trained on whole-spine views.
* **Knee X-rays from the web** (36, all views): 21 refused: choose_knee; 5 graded as knee (auto-cropped); 3 refused: multiple_images; 3 graded as knee; 3 refused: unclear_radiograph; 1 refused: unsupported_anatomy. Side views, kneecap views
  and implant films are refused; two-knee films get the one-click choice.
* **Held-out project data through the full pipeline:** synthetic spine val 300 {'graded as spine': 299, 'refused: unclear_radiograph': 1} median ms 653; real hospital spines (JUST) 336 {'graded as spine': 299, 'refused: spine_not_visible': 27, 'refused: region_uncertain': 9, 'refused: unsupported_view': 1} median ms 662.
  The hospital set contains side views and partial films, which is what `spine_not_visible` and
  `unsupported_view` catch.

**The describer** is cross-validated (each image named by a model that never saw it): 89.9 %
exact kind, 94.6 % right category of kind, 99.0 % photo/document versus
medical image; it commits to a name for 84.5 % of images and is right 96.8 % of
those times. In the table above it had been fitted on the same web images, so the *naming* there is
optimistic; the refusal counts also benefit from that for the describer's veto. Its weakest classes
have 14-28 examples each.

Limits, stated plainly: this is a few hundred web images, not a clinical validation; rare image
types will still surprise it; and none of this makes a grade more accurate - it only stops the
system from grading what it should not. `SOA_SCOPE_GATE_TOLERANCE`,
`SOA_DESCRIBER_VETO_CONFIDENCE` and `SOA_REQUIRE_SPINE_COLUMN` move the operating point.

---

## Report page and plain-language explanation

* `/report/:scanId` is a stand-alone, printable report for any stored scan; history rows link to it.
  The same `ReportView` component renders the result on the Analyze page.
* The layout follows the width of the report itself (a CSS container query): one column on a phone
  or in the narrow Analyze panel, radiograph pinned beside the findings when there is room.
* Every report opens with **"In simple words"** (`app/ml/plain_language.py`): what was looked at,
  what was measured, what it usually means, how far to trust it (with the held-out accuracy of that
  output) and what to do next.

---

## Repository layout

```
backend/                  FastAPI service + PyTorch models
  app/
    config.py             All runtime settings (env-overridable, SOA_ prefix)
    main.py               App factory, lifespan warmup, middleware
    database.py           SQLAlchemy engine/session (PostgreSQL, psycopg 3)
    models_db.py          ScanRecord ORM (JSONB report column)
    api/                  Route modules: health, meta, analyze, scans
    ml/
      grading.py          CLINICAL SOURCE OF TRUTH — Cobb bands + KL grades
      preprocess.py       OpenCV pipeline + image-quality metrics
      architectures.py    OrthoNet (transfer learning) + RegionRouter
      gradcam.py          Grad-CAM, heatmap blending, ROI extraction
      cobb.py             Cobb angle: geometric trace + model reconciliation
      scope_gate.py       Input gate: rejects anything that is not a spine/knee radiograph
      image_checks.py     Unreadable / several-radiographs checks (no network)
      describer.py        Names what a refused upload is
      rejection.py        Reason, title and message for every refusal
      crop_suggestions.py Finds knee joints / single radiographs inside a larger picture
      spine_column.py     Learned spinal-column locator (drawn markings, cross-check angle)
      plain_language.py   Patient-facing explanation
      registry.py         Loads/warms all four networks (per-network input size)
      inference.py        End-to-end scan orchestration
  ml/
    dataset.py            Class-per-directory loader + augmentation
    train.py              Two-phase transfer-learning training
    evaluate.py           Per-grade precision/recall/F1 + confusion matrix
  scripts/
    setup_postgres.py     Creates the PostgreSQL role, database and tables (idempotent)
    install_weights.py    Converts the Colab runs into serving checkpoints in weights/
    fit_scope_gate.py     Builds weights/scope_gate.pt (the input gate) from in-scope radiographs
    fetch_web_testset.py  Downloads a labelled real-world test set from Wikimedia Commons
    fit_describer.py      Fits + cross-validates weights/describer.pt
    evaluate_web_testset.py  Runs the whole pipeline over the web test set
  research/               Paper experiments: Colab notebook, dataset prep, training harness, evaluations
  tests/                  pytest suite (unit + pipeline + PostgreSQL API tests)
  weights/                Trained checkpoints land here (gitignored)
  storage/                Uploaded/processed images and Grad-CAM heatmaps (gitignored)
docker-compose.yml        Optional PostgreSQL container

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

cp .env.example .env                       # edit SOA_DATABASE_URL if needed
python scripts/setup_postgres.py           # creates role + database + tables (asks for the postgres admin password)
python scripts/install_weights.py --results <path to research/results>   # trained checkpoints -> weights/
python scripts/fit_scope_gate.py --data <path to research/data>          # input gate -> weights/scope_gate.pt
python ml/train_spine_column.py --data <.../_downloads/spinal_ai2024>    # spine markings -> weights/spine_column.pt
python scripts/fetch_web_testset.py --out <web>                          # real-world images (review the folders)
python scripts/fit_describer.py --web <web> --data <path to research/data>   # describer -> weights/describer.pt
uvicorn app.main:app --port 8000
```

**Database and migrations.** `SOA_DATABASE_URL` accepts a local server or a hosted one such as Neon
(paste the connection string as-is). At every start-up `app/migrations.py` takes a lock, applies any
pending versioned step, then compares the models with the live database and adds any missing table,
column or index (it never drops or alters data). `python scripts/migrate.py [--status]` does the same
on demand. The tests use `SOA_TEST_DATABASE_URL` so they never write to the real database.

No PostgreSQL server? `docker compose up -d db` (repo root) starts one that matches the default
`SOA_DATABASE_URL`; `setup_postgres.py` is then optional.

The API is at <http://127.0.0.1:8000>, docs at `/docs`; `GET /api/ready` reports the database and
model state. Run the tests with `python -m pytest` (the API tests need PostgreSQL).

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
  spine_detect/
    train/{normal,scoliosis,spondylolisthesis}/*.png
    val/{normal,scoliosis,spondylolisthesis}/*.png
```

```bash
cd backend
python ml/train.py --branch knee   --data data/knee   --epochs 30
python ml/train.py --branch spine  --data data/spine  --epochs 40
python ml/train.py --branch spine_detect --data data/spine_detect --backbone densenet121
python ml/train.py --branch router --data data/router --epochs 10

python ml/evaluate.py --branch knee --data data/knee/test
```

Checkpoints are written to `backend/weights/` — restart the API and the branch reports
`calibrated: true`. Image size defaults to what the paper used (knee/router 224, spine 320).
The full GPU experiment suite (all datasets, ablations, 5-fold, ensembles) is in `backend/research/`.

Training strategy: frozen-backbone warmup then full fine-tune with discriminative learning rates
and cosine decay; class imbalance handled with inverse-frequency loss weights *and* a balanced
sampler; regularised with label smoothing, dropout and early stopping on **balanced** accuracy
(mean per-class recall — the honest metric on skewed grade distributions).

---

## Performance

Measured on CPU (no GPU), 320×320 input, per scan, with the untrained demo networks (the paper's Table VI reports the trained networks: knee 0.67 s and spine 1.20 s with Grad-CAM on a 12-core laptop):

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
| `GET`    | `/api/ready`                    | True only once models are warm and PostgreSQL answers |
| `GET`    | `/api/meta/config`              | Upload limits, thresholds                |
| `GET`    | `/api/meta/scales`              | Full clinical grading scales             |
| `GET`    | `/api/meta/models`              | Loaded backbones, checkpoints, metrics   |
| `POST`   | `/api/analyze`                  | Analyse a radiograph (422 `unsupported_image` if it is not a spine/knee X-ray) |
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
