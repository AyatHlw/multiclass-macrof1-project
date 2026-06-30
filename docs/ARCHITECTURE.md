# ARCHITECTURE

How the repository is organized, how data flows from raw CSV to `submission.csv`, and
the conventions every module follows. Cross-references: `../PROJECT_ROADMAP.md` (the plan),
`ENGINEERING_DECISIONS.md` (the why), `../PROJECT_STATE.md` (current status).

## Repository structure

```
multiclass-macrof1-project/
├── README.md                     # project homepage
├── PROJECT_ROADMAP.md            # authoritative 16-stage master plan
├── PROJECT_STATE.md              # living status (update every stage)
├── requirements.txt              # pinned dependencies
├── data/                         # raw datasets (DVC-tracked in future)
│   ├── train.csv                 # 3200 x (ID + f1..f21 + target)
│   └── test.csv                  # 3200 x (ID + f1..f21)
├── src/                          # all importable pipeline code
│   ├── config.py                 # Stage 0: paths, seed, schema, CV settings
│   ├── data.py                   # Stage 1: validated loader -> DataBundle
│   ├── eda.py                    # Stage 2: conclusions builder -> JSON
│   └── validation.py             # Stage 3: CV harness + decision seam
├── notebooks/
│   └── eda_stage2_improved.ipynb # Stage 2 visual EDA (imports src/)
├── artifacts/                    # generated, machine-readable outputs
│   └── eda_conclusions.json      # Stage 2 -> Stage 4 contract
└── docs/                         # this documentation set
    ├── ARCHITECTURE.md
    ├── ENGINEERING_DECISIONS.md
    └── HANDOFF.md
```

### Purpose of every folder

- **`data/`** — immutable raw inputs. Never written to by code. Future: DVC-tracked.
- **`src/`** — all reusable logic. Notebooks and future scripts import from here; logic is never duplicated in notebooks.
- **`notebooks/`** — exploration and reporting only. No load/validation logic of their own; they call `src/`.
- **`artifacts/`** — generated outputs that are inputs to later stages (conclusions JSON now; thresholds, models, OOF matrices later).
- **`docs/`** — permanent engineering context so the repo is self-contained.

## Purpose of every Python module

| Module | Stage | Responsibility | Key public API |
|--------|------:|----------------|----------------|
| `config.py` | 0 | Single source of truth | `SEED`, `set_global_seed()`, `SCHEMA`, `CV`, `*_PATH` |
| `data.py` | 1 | Load + validate (data contract) | `load_data() -> DataBundle`, `DataBundle.model_feats` |
| `eda.py` | 2 | Derive + persist conclusions | `build_conclusions() -> dict`, `cramers_v()` |
| `validation.py` | 3 | Score any pipeline identically | `cross_validate_oof() -> CVResult`, `decide()`, `evaluate_proba()`, `make_splitter()` |

## Data flow (raw → submission)

```mermaid
flowchart TD
    A[data/train.csv + data/test.csv] --> B[config.py: paths, seed, schema]
    B --> C[data.py: load_data]
    C -->|asserts, dtypes, leakage, hash| D[DataBundle\nX_train,y_train,X_test,ids_test\nfeature map, drop_list]
    D --> E[eda.py: build_conclusions]
    E --> F[artifacts/eda_conclusions.json]
    D --> G[Stage 4 preprocessing.py\npipeline factories]
    F -->|feature map, drop_list, drift| G
    G --> H[validation.py: cross_validate_oof]
    H --> I[CVResult\nmacro F1 mean±std, per-class F1\nconfusion matrix, OOF proba]
    I --> J[Stage 9 HPO]
    I --> K[Stage 10 threshold tuning\ndecide + evaluate_proba on OOF]
    K --> L[artifacts/thresholds.json]
    J --> M[Stage 12 model comparison\nMLflow]
    L --> M
    M --> N[Stage 13 final fit on full train]
    N -->|decide with frozen thresholds| O[test predictions]
    O --> P[Stage 14 submissions/submission.csv]
    H -.logged by.-> Q[(MLflow: params, metrics,\nartifacts, data_hash)]
```

## Interaction between modules

- `data.py` imports `config` (schema, paths). Everything else imports `data` for a validated `DataBundle`.
- `eda.py` consumes a `DataBundle`, writes the JSON contract; never re-loads raw CSVs itself.
- `validation.py` is model-agnostic: it accepts an **unfitted** sklearn-compatible pipeline, clones it per fold, and never preprocesses. Stage 4 pipelines plug in here unchanged.
- The conclusions JSON decouples Stage 2 from Stage 4: preprocessing reads the drop list (currently `f19`, constant in test) / feature map from the artifact, not from hardcoded literals.

## Pipeline overview

```mermaid
flowchart LR
    subgraph "per CV fold (leakage-safe)"
        X[train fold] --> S[clone(pipeline).fit]
        S --> P[predict_proba on val fold]
        P --> A[align columns to canonical class order]
    end
    A --> O[accumulate OOF proba]
    O --> M[Macro F1 mean±std, per-class F1, confusion]
```

## Validation pipeline

- **Splitter:** `RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)` via `make_splitter()` (shared so every stage uses identical folds).
- **Per fold:** `clone(estimator).fit(train)` → `predict_proba(val)` → reorder columns to `sorted(classes)` → fold Macro F1 (argmax).
- **OOF:** each row predicted once per repeat; probabilities **averaged across repeats**; integrity asserted (`seen == n_repeats`).
- **Decision seam:** `decide(proba, classes, thresholds=None)` — argmax by default, `argmax(proba / thresholds)` with a per-class multiplier vector. The same function is used in CV, Stage 10 tuning, and Stage 13 inference.
- **Outputs:** `CVResult` with `.macro_f1_mean/.macro_f1_std`, `.per_class_f1_mean`, `.confusion_matrix`, `.oof_proba`, `.to_metrics_dict()/.to_params_dict()`.

## MLflow integration (planned, Stage 11)

The harness is **pure** (no logging). A thin wrapper will, per run: start a run, log `CVResult.to_params_dict()` + `to_metrics_dict()`, log artifacts (confusion matrix image, `oof_proba.npy`, thresholds, fitted pipeline, resolved config, **data_hash**), and use **nested runs** for folds/HPO trials. Final model registered in the MLflow Model Registry.

```mermaid
flowchart LR
    R[run config] --> W[mlflow wrapper]
    W --> H[cross_validate_oof]
    H --> CR[CVResult]
    CR --> W
    W --> ML[(mlruns/ : params, metrics, artifacts, tags)]
    W --> REG[(Model Registry: final pipeline)]
```

## Future DVC integration (planned, Stage 15)

- `dvc init`; track `data/*.csv` and large `artifacts/*` with `dvc add`; push to a remote.
- Define a `dvc.yaml` pipeline: `load → eda → cv → threshold → infer → submission`, each stage with deps/outs so `dvc repro` regenerates the submission deterministically.
- Git stores code + `.dvc` pointers + `dvc.lock`; DVC stores data/artifacts. Together with the data hash this gives end-to-end lineage.

## Kaggle execution workflow

- Kaggle mounts data under `/kaggle/input/<dataset>/`. Override paths without code edits:
  `DATA_DIR=/kaggle/input/<dataset> TRAIN_FILE=train.csv TEST_FILE=test.csv`.
- Copy `src/` into the Kaggle notebook (or attach the repo as a Kaggle dataset) and `sys.path.append` it; call the same `load_data` / `cross_validate_oof`.
- Write the submission to `/kaggle/working/submission.csv`.
- MLflow is typically disabled on Kaggle; log to `CVResult` and print, or to a local `mlruns/` under `/kaggle/working`.

## Local development workflow

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/data.py        # Stage 1 contract
python src/eda.py         # regenerate artifacts/eda_conclusions.json
python src/validation.py  # Stage 3 smoke test
```

## Design principles

1. **Single source of truth** — config holds paths/seed/schema/CV; no magic numbers elsewhere.
2. **Data contract first** — nothing runs on unvalidated data; assertions fail loudly.
3. **Leakage-safe by construction** — fold-scoped fitting via per-fold `clone`.
4. **One decision seam** — `decide()` shared by CV, tuning, inference (no train/serve skew).
5. **Pure core, thin side-effects** — harness returns data; logging/persistence wrap it.
6. **Artifacts as contracts** — stages communicate via files (e.g. `eda_conclusions.json`), not via shared notebook state.
7. **Reproducible** — global seed, pinned deps, logged data hash, deterministic folds.

## Engineering conventions

- Modules importable both as `python src/x.py` and `from x import ...` (try/except relative-import shim).
- Public results are **dataclasses** with computed properties; metric dicts are MLflow-ready.
- Type hints throughout; docstrings state the stage and contract.
- No blanket `warnings.filterwarnings('ignore')`.
- Canonical class order is `sorted(unique(y))`; probability columns always reordered to it.
- Paths are repo-relative by default and overridable by environment variables.
