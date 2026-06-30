# PROJECT STATE

> Living document. Update it at the end of every stage. It must always reflect the
> repository's current reality. Last updated: end of **Stage 3**.

## Completion status

**3 of 16 stages complete (Stages 0–3). Next: Stage 4 (preprocessing).**

| Stage | Name | Status |
|------:|------|--------|
| 0 | Project organization & config | ✅ done |
| 1 | Data loading & integrity validation | ✅ done |
| 2 | EDA & machine-readable conclusions | ✅ done |
| 3 | Validation strategy (repeated stratified CV + OOF) | ✅ done |
| 4 | Preprocessing | ⏳ **next** |
| 5 | Feature engineering | ◻ pending |
| 6 | Baselines | ◻ pending |
| 7 | Class-imbalance strategy | ◻ pending |
| 8 | Model selection | ◻ pending |
| 9 | Hyperparameter tuning | ◻ pending |
| 10 | Decision-threshold optimization | ◻ pending |
| 11 | Experiment tracking (MLflow) | ◻ pending |
| 12 | Model comparison & selection | ◻ pending |
| 13 | Final fit & inference | ◻ pending |
| 14 | Submission generation | ◻ pending |
| 15 | Reproducibility & handoff | ◻ pending |

## Current architecture (implemented)

```
config.py  ──>  data.py  ──>  eda.py  ──>  artifacts/eda_conclusions.json
   │              │                              │
   │              └──────────────┐               │ (input contract for Stage 4+)
   └── seed, paths, schema, CV   ▼
                           validation.py  (cross_validate_oof, decide, evaluate_proba)
```

See `docs/ARCHITECTURE.md` for the full diagram and data flow.

## Existing modules (`src/`)

- **`config.py`** — `SEED=42`, `set_global_seed()`, repo-relative paths (env-overridable), `Schema` (data contract), `CVConfig` (`n_splits=5, n_repeats=3 → 15 folds`), singletons `SCHEMA`, `CV`.
- **`data.py`** — `load_data() -> DataBundle`. Hard integrity assertions, dtype enforcement, structural leakage check, duplicate label-consistency, SHA-256 hash, feature-type map, drop list. `DataBundle.model_feats` = features minus drop list.
- **`eda.py`** — `build_conclusions(DataBundle, X_test) -> dict` (written to JSON); `cramers_v()`. MI ranking, Kruskal–Wallis, guarded chi-square, effect-size KS drift.
- **`validation.py`** — `cross_validate_oof(estimator, X, y) -> CVResult`; `decide(proba, classes, thresholds)`; `evaluate_proba(...)`; `make_splitter()`. Leakage-safe per-fold cloning; repeat-averaged OOF; pure (no logging).

## Existing artifacts

- **`artifacts/eda_conclusions.json`** — keys: `data_hash, seed, feature_type_map, drop_list, drop_reasons, model_features, n_duplicate_rows, imbalance, signal_ranking_mutual_info, continuous_signal, binary_signal, drift`. This is the Stage-2 → Stage-4 contract.

## Existing notebooks

- **`notebooks/eda_stage2_improved.ipynb`** — imports `src/` modules; corrected visual EDA; emits the conclusions artifact. No blanket warning suppression; seed set; config-driven paths.

## Existing datasets

- **`data/train.csv`** — 3,200 rows, `ID + f1..f21 + target`.
- **`data/test.csv`** — 3,200 rows, `ID + f1..f21` (no label).
- Reference integrity hash: `data_hash = c110de3bd47d6ddc`.
- (Not present yet) `data/sample_submission.csv` — required to confirm submission format in Stage 14.

## Current validation strategy

RepeatedStratifiedKFold, **5 splits × 3 repeats = 15 folds**, seed 42. Reports Macro F1 mean ± std, per-class F1, aggregated confusion matrix, and a **repeat-averaged OOF probability matrix**. Pipeline cloned per fold (leakage-safe). OOF integrity asserted (each row predicted exactly 3 times). Decision via `decide()` (argmax default; per-class multiplier seam for Stage 10).

## Current preprocessing decisions (frozen in EDA, not yet coded)

- **Drop `f19`** (constant in test).
- **6 continuous** scaled only for linear/distance models (in-fold); **15 binary** kept as 0/1, no one-hot.
- **No imputation** (no missing values); **no outlier clipping** (bounded, normalized, anonymized).
- **Monitor drift** on f2 (large), f10/f14/f20 (moderate) — they are also the strongest features.

## Current assumptions

- Metric is **Macro F1** (confirmed).
- Target is **nominal** (no ordinal structure) — drives use of Cramér's V, not point-biserial.
- Test set is in-distribution enough to model directly (modest drift, no domain adaptation needed).
- No group/time structure (ID is a plain identifier).
- `sample_submission.csv` format is `ID,target` (to be confirmed when the file is available).

## Known limitations

- Only ~4 continuous features carry real signal; binaries individually ≈ 0 MI.
- 93 class1 / 191 class2 rows → high variance on minority metrics; thresholds tuned on tiny OOF samples risk overfitting (mitigate via pooled OOF + held-out repeat).
- The strongest features drift between train/test — a generalization risk.

## Technical debt

- **`imbalanced-learn` not installed** in the original sandbox → Stage 7 in-fold SMOTE verified by contract, not a live run. Add to env before Stage 7.
- **No MLflow yet** — Stages 0–3 results were printed, not logged. Stage 11 backfills logging conventions; earlier baselines (Stage 6) should be logged when run.
- **No `sample_submission.csv`** — submission format unconfirmed.
- **No CI / unit tests** — assertions live inside modules; consider extracting tests in Stage 15.

## Pending engineering tasks

- Implement Stage 4 preprocessing pipeline factories (`src/preprocessing.py`).
- Add `imbalanced-learn`, `lightgbm`, `mlflow`, `optuna` to the environment as their stages arrive.
- Obtain and validate `sample_submission.csv`.

## Immediate next step — Stage 4 (preprocessing)

Build `src/preprocessing.py` exposing two unfitted-`Pipeline` factories (tree: no scaling; linear: in-fold `StandardScaler`), reading the drop list and feature map from `artifacts/eda_conclusions.json`, and verify them by running through `validation.cross_validate_oof` with no leakage. See `docs/HANDOFF.md` for the step-by-step.
