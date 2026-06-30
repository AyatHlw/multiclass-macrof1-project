# HANDOFF

For the engineer (human or another Claude instance) taking this over. Read this,
`../PROJECT_STATE.md`, and `../PROJECT_ROADMAP.md` — you will not need the original chat.

## Project objective

Predict a 3-class `target` for 3,200 test rows from 21 anonymized features, maximizing
**Macro F1**. Deliverable: `submissions/submission.csv` (`ID,target`), produced by a
reproducible pipeline.

## Current status (end of Stage 3)

Stages 0–3 complete and verified: config + seed, validated loader, EDA conclusions
artifact, and the cross-validation harness. **Next is Stage 4 (preprocessing).**
Run `python src/data.py && python src/eda.py && python src/validation.py` to confirm a
healthy checkout (expect data hash `c110de3bd47d6ddc` and a Macro F1 print around 0.90
for the logistic smoke test).

## Important implementation details

- **Entry point is always `data.load_data()`** → returns a `DataBundle`. Use
  `bundle.model_feats` (features minus the drop list) as `X` columns; never hand-pick.
- **The conclusions artifact is the contract.** Read `artifacts/eda_conclusions.json`
  for the feature-type map, `drop_list` (`f19`), signal ranking, and drift verdict.
  Do not re-derive these or hardcode them.
- **Scoring is always `validation.cross_validate_oof(pipeline, X, y)`.** Pass an
  **unfitted** sklearn-compatible `Pipeline`; it is cloned and fit per fold. Read
  `result.macro_f1_mean ± result.macro_f1_std` and `result.oof_proba`.
- **Labels come only from `validation.decide(proba, classes, thresholds)`.** Stage 10
  will produce the threshold vector; inference (Stage 13) reuses this exact function.
- **Seed everything via `config.set_global_seed()`** at the top of any script.

## Current assumptions (validate if anything changes)

- Metric = Macro F1 (confirmed). Target is nominal (no ordering). Test is in-distribution
  enough to model directly. No group/time structure. Submission format `ID,target`
  (confirm against the real `sample_submission.csv` when available).

## Known risks

- **Tiny minorities** (93 / 191): minority metrics are high-variance; thresholds tuned on
  small OOF samples can overfit → use pooled OOF + a held-out repeat (Stage 10).
- **Drift in the strongest features** (f2 large; f10/f14/f20 moderate): CV may overstate
  test performance. Watch the gap between CV and any held-out/LB score.
- **`imbalanced-learn` not yet installed**; Stage 7 SMOTE verified by contract only.
- **No MLflow yet**; Stages 0–3 results were printed. Backfill logging in Stage 11.

## What should NEVER be changed (invariants)

1. **No fitting on full data.** All scaling/encoding/resampling/calibration/thresholds fit
   inside CV folds. Do not pre-transform the whole dataset.
2. **Stratified CV with a fixed seed.** Do not switch to a plain holdout or unstratified split.
3. **The single `decide()` seam.** Do not introduce a separate thresholding path at inference.
4. **The data contract.** Do not weaken `load_data()` assertions to "make data fit"; fix the data or the schema deliberately.
5. **`f19` stays dropped** (constant in test) unless the test set changes.
6. **Macro F1 is the only headline objective.** Do not optimize accuracy.

## What can safely evolve

- `CVConfig` repeats (3 → 5 for final comparison; 2 for fast HPO).
- The model zoo and hyperparameters (Stages 8–9).
- Engineered features (Stage 5) — gated by CV.
- Preprocessing specifics *within* the leakage-safe pipeline (e.g. scaler choice for linear models).
- Threshold-tuning method (pooled vs per-fold), calibration on/off.
- Adding MLflow/DVC/tests.

## Immediate priorities

1. Implement **Stage 4** (`src/preprocessing.py`).
2. Add **Stage 6** baselines and start **MLflow** logging conventions early (don't wait for Stage 11 to log baselines).
3. Acquire `sample_submission.csv`; confirm format.
4. Add `imbalanced-learn`, `lightgbm`, `mlflow`, `optuna` to the env as their stages arrive.

## How to continue from Stage 4 (concrete)

1. Create `src/preprocessing.py` with two factories returning **unfitted** `Pipeline`s:
   - `make_tree_pipeline(estimator)` → `Pipeline([("clf", estimator)])` (no scaling; trees are scale-invariant).
   - `make_linear_pipeline(estimator)` → `Pipeline([("scaler", StandardScaler()), ("clf", estimator)])`.
   Both operate on `bundle.model_feats` (so `f19` is already excluded). Keep binaries as 0/1.
2. Load the feature map / drop list from `artifacts/eda_conclusions.json` (not literals).
3. Verify leakage-safety: run each pipeline through `cross_validate_oof` and confirm a sane
   Macro F1; confirm the scaler is re-fit per fold (it is, because the harness clones).
4. Update `PROJECT_STATE.md` (mark Stage 4 done; record decisions) and log the run when MLflow lands.
5. Proceed to Stage 6 baselines, then 7 (imbalance), reusing the same harness.

## Useful commands

```bash
python src/data.py        # Stage 1 contract (asserts; prints hash, feature map, drop list)
python src/eda.py         # Stage 2 (regenerates artifacts/eda_conclusions.json)
python src/validation.py  # Stage 3 smoke test (LogReg ~0.90 Macro F1)
```
