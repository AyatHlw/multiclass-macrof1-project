# PROJECT ROADMAP — Engineering Master Plan

**Problem:** supervised 3-class classification on anonymized tabular data.
**Evaluation metric:** **Macro F1** (unweighted mean of per-class F1) — *confirmed*.
**Authoritative source:** this document is the implementation guide. Code must conform to it; when code and roadmap disagree, reconcile here first.

---

## 0. Governing principles (read before any stage)

1. **Macro F1 governs every decision.** class3 (91.1%) yields a near-free ~0.95+ F1; the score is decided by class1 (93 rows) and class2 (191 rows). Engineering effort is spent on the minorities and on validation stability, not on exotic models.
2. **Macro F1 is threshold-sensitive and not sample-decomposable.** `argmax` is rarely the macro-F1-optimal operating point under this skew → decision-threshold optimization is a dedicated stage (Stage 10), not a detail.
3. **Validation variance is the primary adversary.** Macro F1 on ~18 class1 rows per fold is noisy; the harness exists to average that noise out and report mean ± std.
4. **Leakage-safe by construction.** Every fit-on-data step (scaling, encoding, resampling, calibration, threshold choice) is fit *inside* the CV fold, never on full data.
5. **Reproducibility is non-negotiable.** Single global seed, pinned dependencies, logged data hash, deterministic folds.

### Verified dataset facts (from Stages 1–2)

- 3,200 train / 3,200 test rows; columns `ID + f1..f21 + target`. No missing values.
- **6 continuous** features: `f1, f2, f9, f10, f14, f20`. **15 binary** features (the rest), all sparse.
- **Severe imbalance:** class3 2,916 (91.1%), class2 191 (6.0%), class1 93 (2.9%).
- **Signal (mutual information):** `f10 (0.282) > f14 (0.141) > f9 (0.114) > f2 (0.096)` ≫ everything else; binaries ≈ 0.
- **Drop list:** `f19` — constant (all-zero) in the test set, so it cannot affect any test prediction.
- **Train/test drift (effect-size / KS statistic):** `f2` large (0.278), `f10/f14/f20` moderate (0.13–0.16), `f9` small, `f1` negligible. The strongest features also drift — a stability risk to monitor in Stages 4–5.
- 57 duplicate feature-rows in train, all label-consistent (not contradictory; negligible CV effect).
- No train feature-row appears in test (no structural leakage). Reference `data_hash = c110de3bd47d6ddc`.

---

## Stage 0 — Project organization & environment

- **Objective.** Stand up a reproducible, leakage-resistant skeleton before modeling.
- **Why it exists.** Most "irreproducible result" and "great CV / bad leaderboard" failures are decided by structure, not models.
- **Engineering decisions.** Central `src/config.py` (paths, seed, schema, CV settings); repo-relative paths overridable by env vars; one global `SEED = 42` via `set_global_seed()`; pinned `requirements.txt`; MLflow tracking decided here (local file store).
- **Alternatives considered.** Notebook-only project (rejected: not reusable, leak-prone); hardcoded paths (rejected: non-portable); per-script seeds (rejected: drift).
- **Deliverables.** Runnable skeleton; config importable; seed function; directory layout; pinned deps.
- **Acceptance criteria.** `python -c "from config import CV, SCHEMA, set_global_seed"` works; no hardcoded absolute paths in code.
- **Dependencies.** None.
- **Expected outputs.** `src/config.py`, `requirements.txt`, repo tree.
- **Common pitfalls.** Magic numbers scattered in code; environment not pinned (boosting libs change defaults between versions).
- **Transition.** With config + seed in place, Stage 1 can assert against the schema defined here.

## Stage 1 — Data loading & integrity validation

- **Objective.** Load train/test deterministically and *assert* they match the schema (a data contract).
- **Why it exists.** Cheap assertions catch corruption/schema drift before they poison every downstream number; this is the production "data contract" layer.
- **Engineering decisions.** `load_data()` returns a `DataBundle`; **hard assertions** (not prints) for shape, missing values, target labels ⊆ {class1,class2,class3}, ID uniqueness + train/test disjointness, binaries ⊆ {0,1}, column consistency; **dtype enforcement** (int8 binaries, float64 continuous); **structural leakage check** (no train feature-row verbatim in test); duplicate-row **label-consistency** check; **SHA-256 data hash**; feature-type map + **drop list with reasons** (f19 via constant-in-test).
- **Alternatives considered.** Print-and-eyeball checks (rejected: don't fail loudly); `nunique()<=2` to define binary (rejected: accepts {0,7}; we enforce ⊆ {0,1}); train-side variance threshold for the drop list (rejected: constant-in-test is a stronger, principled rule).
- **Deliverables.** `load_data()` returning `X_train, y_train, X_test, ids_test` (+ feature map, drop list, hash); all assertions passing.
- **Acceptance criteria.** `python src/data.py` prints "data contract PASSED", hash `c110de3bd47d6ddc`, 6 continuous / 15 binary, drop `['f19']`, 20 model features.
- **Dependencies.** Stage 0 (schema, seed).
- **Expected outputs.** `src/data.py`; `DataBundle` consumed by all later stages.
- **Common pitfalls.** Leaving dtypes to pandas inference; skipping the leakage check; treating duplicates as contradictory when they are label-consistent.
- **Transition.** A validated `DataBundle` is the only entry point Stage 2+ may use.

## Stage 2 — EDA & machine-readable conclusions

- **Objective.** Convert inspection into a frozen set of decisions the pipeline encodes, emitted as a machine-readable artifact.
- **Why it exists.** With anonymized features, EDA is the only source of truth; downstream stages must read decisions, not re-derive them.
- **Engineering decisions.** `build_conclusions()` computes (and writes `artifacts/eda_conclusions.json`): imbalance, **mutual-information** signal ranking, Kruskal–Wallis per continuous feature, **Cramér's V** per binary feature, **guarded chi-square** (`chi2_reliable` flag when min expected cell < 5), and **effect-size drift tiers** (KS statistic, not p-value). EDA uses **train only** for signal; test only for feature drift.
- **Alternatives considered.** Point-biserial on an ordinally-encoded nominal target (rejected: invalid, order-dependent → replaced by Cramér's V); raw chi-square on sparse binaries (rejected: asymptotics invalid → guarded); KS p-value as drift verdict (rejected: at n=3,200 any tiny shift is "significant" → use effect size); printed-only summary (rejected: not machine-readable).
- **Deliverables.** `eda_conclusions.json` (feature map, drop list, signal ranking, drift verdict, imbalance) + refactored EDA notebook.
- **Acceptance criteria.** JSON regenerates deterministically; MI top-4 = f10>f14>f9>f2; drift verdict flags f2 large + f10/f14/f20 moderate; 10 of the 14 analyzed binaries (f19 excluded as dropped) flagged chi-square-unreliable.
- **Dependencies.** Stage 1 (`DataBundle`).
- **Expected outputs.** `src/eda.py`, `notebooks/eda_stage2_improved.ipynb`, `artifacts/eda_conclusions.json`.
- **Common pitfalls.** Using test labels (there are none) or test features for signal; acting on IQR "outliers" (explicitly informational-only); blanket warning suppression hiding real statistical warnings.
- **Transition.** `eda_conclusions.json` is the input contract for Stage 4 (feature map, drop list, drift flags).

## Stage 3 — Validation strategy (the evaluation backbone)

- **Objective.** A reusable harness every later number is measured on.
- **Why it exists.** Under Macro F1 with 93 class1 rows, a single split is dominated by luck; the harness preserves class ratios and averages split-to-split variance.
- **Engineering decisions.** `cross_validate_oof(estimator, X, y)` runs **RepeatedStratifiedKFold (5×3=15)**, clones the pipeline **per fold** (leakage-safe), returns `CVResult` (per-fold Macro F1 mean±std, per-class F1, aggregated confusion matrix, **repeat-averaged OOF probability matrix**). A single decision seam `decide(proba, classes, thresholds)` (argmax default; per-class multiplier form) is used by CV, Stage 10, and inference. `make_splitter()` gives identical folds across stages. The harness is **side-effect-free** (MLflow wraps it).
- **Alternatives considered.** Holdout (rejected: too few minorities); non-repeated K-Fold (acceptable but noisier — repeats are cheap); 10-fold (rejected: ~9 class1/fold); GroupKFold (rejected: no group key; duplicates negligible); TimeSeriesSplit (rejected: no temporal axis); harness-side preprocessing (rejected: leakage).
- **Deliverables.** `cross_validate_oof`, `CVResult`, `decide`, `evaluate_proba`, `make_splitter`.
- **Acceptance criteria.** `python src/validation.py` prints Macro F1 mean±std; OOF integrity asserted (each row predicted exactly `n_repeats` times); folds reproducible across calls.
- **Dependencies.** Stages 0–2 (config, `DataBundle`, model-feature list).
- **Expected outputs.** `src/validation.py`; `CVResult` consumed by Stages 6–12.
- **Common pitfalls.** Early-stopping `eval_set` on the outer validation fold (mild leakage → use an inner split in Stage 9); forgetting to align `predict_proba` columns to canonical class order.
- **Transition.** Any estimator/pipeline can now be scored identically; Stage 4 builds the pipelines this harness consumes.

## Stage 4 — Preprocessing (leakage-safe pipeline) — NEXT

- **Objective.** Define minimal, correct transforms wrapped so they fit only on training folds.
- **Why it exists.** Data is clean; correctness (fit-inside-fold) matters more than complexity. The classic leak is a scaler/resampler fit on full data.
- **Engineering decisions (planned).** Two pipeline templates: a **tree template** (no scaling) and a **linear template** (in-fold `StandardScaler`); drop `f19` per the conclusions artifact; keep binaries as 0/1 (no one-hot); **no imputation** (no missing values); **no outlier clipping** (bounded, normalized, anonymized features). Wrap as a single sklearn `Pipeline` so fitting is fold-scoped. Flag f2/f10/f14/f20 drift for monitoring.
- **Alternatives considered.** One-hot binaries (rejected: already binary); global scaling (rejected: leakage); outlier winsorizing (rejected: destroys signal on anonymized ratios); log transforms (rejected: tree-invariant, dubious on bounded ratios).
- **Deliverables.** `src/preprocessing.py` exposing pipeline factories returning unfitted `Pipeline`s ending in a placeholder estimator.
- **Acceptance criteria.** Pipelines run inside `cross_validate_oof` with no leakage; reproduce a sane Macro F1; scaler statistics demonstrably fold-scoped.
- **Dependencies.** Stages 1–3 (`DataBundle.model_feats`, conclusions artifact, harness).
- **Expected outputs.** Pipeline factories consumed by Stages 6–9.
- **Common pitfalls.** Importing the drop list as a literal instead of reading the artifact; scaling binaries.
- **Transition.** Pipelines feed the baselines (Stage 6) and models (Stage 8).

## Stage 5 — Feature engineering (optional, CV-gated)

- **Objective.** Test a small set of statistically-defensible features; keep only what CV rewards.
- **Why it exists.** Anonymization forbids domain features; realistic upside is modest (signal concentrated in ~4 features).
- **Engineering decisions (planned).** Candidates: a **count of active rare binaries**; **ratios/interactions** among `f10/f14/f9/f2` (help linear models mainly). Each accepted only if it beats current best beyond the CV std.
- **Alternatives considered.** Target/likelihood encoding of binaries (rejected: already 0/1, low signal, leakage surface); aggressive automated feature synthesis (rejected: overfits on 3,200 rows).
- **Deliverables.** `src/features.py` (transformers) + an experiment log of keep/drop verdicts.
- **Acceptance criteria.** Every kept feature shows a CV Macro-F1 lift > std; default outcome may be "drop most."
- **Dependencies.** Stages 3–4.
- **Expected outputs.** Optional feature transformers (fold-scoped).
- **Common pitfalls.** Fitting engineered-feature statistics on full data; keeping features on noise-level gains.
- **Transition.** Feature set frozen before HPO (Stage 9).

## Stage 6 — Baselines

- **Objective.** Establish the floor and the linear-signal reference every complex model must beat.
- **Why it exists.** Without baselines, "better" is unmeasurable on a noisy metric.
- **Engineering decisions (planned).** **Majority-class predictor** (always class3 → Macro F1 ≈ 0.32, the floor to crush) and **multinomial logistic regression** with `class_weight='balanced'` + in-fold scaling. Log both to MLflow as reference runs. (Observed smoke test: balanced LogReg ≈ 0.90 Macro F1 — strong, confirming accessible signal.)
- **Alternatives considered.** Stratified-random baseline (weaker reference than majority); skipping baselines (rejected: removes the comparison anchor).
- **Deliverables.** Baseline Macro F1 (mean±std), per-class F1, confusion matrices logged.
- **Acceptance criteria.** Majority ≈ 0.32; logistic baseline reproducible; both in MLflow.
- **Dependencies.** Stages 3–4.
- **Expected outputs.** Reference MLflow runs.
- **Common pitfalls.** Accidentally optimizing accuracy (majority trap); reading a single split.
- **Transition.** All later models compared against these (Stage 12 rule: beat baselines beyond std).

## Stage 7 — Class-imbalance strategy for Macro F1

- **Objective.** Choose, in priority order, the levers that shift the model toward minorities.
- **Why it exists.** Macro F1 equally weights 10–30× rarer classes; an unadjusted model ignores them.
- **Engineering decisions (planned).** Priority: (1) **class weights / cost-sensitive loss** (leakage-free, default on); (2) **threshold tuning** (Stage 10, often the largest gain); (3) **resampling** (SMOTE/under-sampling) only **inside folds**, as a verified experiment. Use `imbalanced-learn` Pipeline for in-fold resampling.
- **Alternatives considered.** Global resampling (rejected: leakage); SMOTE as default (rejected: synthesizes dubious points from 93 class1 rows whose neighbors are mostly binary).
- **Deliverables.** Decision record: weighting on by default; resampling kept only if CV confirms lift.
- **Acceptance criteria.** Each lever evaluated under the harness with mean±std; no global resampling anywhere.
- **Dependencies.** Stages 3–4.
- **Expected outputs.** Imbalance config feeding Stages 8–9.
- **Common pitfalls.** Resampling before splitting; assuming weights alone optimize F1 (they shift probability mass; thresholds finish the job).
- **Transition.** Imbalance handling fixed before model tuning.

## Stage 8 — Model selection

- **Objective.** Choose the model family/families matched to the data profile.
- **Why it exists.** The profile (small-medium tabular, few strong continuous signals, sparse binaries, heavy imbalance) strongly favors certain families.
- **Engineering decisions (planned).** Primary: **gradient-boosted trees** (LightGBM/XGBoost/CatBoost). Keep **logistic regression** (interpretable, calibrated reference) and **random forest** (low-tuning alternative; smoke test ≈ 0.98). Deprioritize SVM/kNN/NN.
- **Alternatives considered.** Neural nets (rejected: overkill for 3,200 rows / ~6 useful features, overfits); kNN (rejected: degrades amid noisy binaries); SVM (rejected: multi-class calibration friction).
- **Deliverables.** Short candidate list with rationale; pipelines wired to the harness.
- **Acceptance criteria.** Each candidate runs under `cross_validate_oof`; results logged.
- **Dependencies.** Stages 4, 7.
- **Expected outputs.** Candidate model pipelines.
- **Common pitfalls.** A sprawling model zoo (multiple-comparison false winners on a noisy metric).
- **Transition.** Candidates proceed to tuning (Stage 9).

## Stage 9 — Hyperparameter tuning

- **Objective.** Tune for Macro F1 without overfitting validation noise.
- **Why it exists.** Defaults rarely sit at the imbalance-aware optimum; but 93 class1 rows make over-tuning easy.
- **Engineering decisions (planned).** Optuna/randomized search over a **focused, regularization-first** space; objective = cross-validated Macro F1 via the harness; **early stopping on an inner split** of the training fold (never the outer validation fold); prefer high-mean + low-variance configs; thresholds tuned *after* (Stage 10), not jointly.
- **Alternatives considered.** Exhaustive grid (rejected: multiple-comparison risk, compute); joint model+threshold search (rejected: double overfitting).
- **Deliverables.** Best config per model + full trial history (MLflow nested runs) + OOF probabilities saved.
- **Acceptance criteria.** Chosen config beats baseline beyond std; trials logged and reproducible.
- **Dependencies.** Stages 3, 6, 8.
- **Expected outputs.** Tuned pipelines + per-model OOF matrices.
- **Common pitfalls.** Leaking the stopping decision through the outer fold; chasing a high mean with high variance.
- **Transition.** Tuned models + OOF feed threshold optimization and comparison.

## Stage 10 — Decision-threshold optimization (mandatory for Macro F1)

- **Objective.** Replace `argmax` with the per-class decision rule maximizing Macro F1.
- **Why it exists.** Under imbalance the macro-F1-optimal cutoffs differ substantially from argmax; this is often the single largest gain.
- **Engineering decisions (planned).** Tune the per-class multiplier vector used by `decide()` on **pooled OOF probabilities** (more stable for tiny class1 than per-fold); optional in-fold **probability calibration** (isotonic/Platt) to stabilize transfer; validate lift on a held-out repeat; prefer the simplest rule capturing most of the gain.
- **Alternatives considered.** Per-fold thresholds averaged (more conservative; viable); tuning on the data thresholds are applied to (rejected: leakage); hard per-class cutoffs (rejected: can leave a row unlabeled).
- **Deliverables.** Frozen threshold vector + its OOF Macro F1 vs argmax + stability note; logged to MLflow.
- **Acceptance criteria.** Thresholds improve pooled-OOF Macro F1 and hold on a held-out repeat; reused verbatim at inference.
- **Dependencies.** Stages 3, 9 (`CVResult.oof_proba`, `decide`, `evaluate_proba`).
- **Expected outputs.** `artifacts/thresholds.json` (planned).
- **Common pitfalls.** Overfitting thresholds to 93 class1 OOF points; re-tuning on test.
- **Transition.** Frozen thresholds applied in inference (Stage 13).

## Stage 11 — Experiment tracking with MLflow (cross-cutting)

- **Objective.** Make every experiment traceable, comparable, reproducible.
- **Why it exists.** A noisy metric + many small experiments make memory-based comparison unreliable.
- **Engineering decisions (planned).** One MLflow experiment; **nested runs** for folds/HPO trials; log params (seed, fold/repeat, model HPs, imbalance strategy, feature set, thresholds), metrics (`CVResult.to_metrics_dict()`), artifacts (confusion matrix, OOF matrix, thresholds, fitted pipeline, feature importances, resolved config, **data hash**); register the final pipeline in the model registry. The harness stays pure; a thin wrapper logs.
- **Alternatives considered.** CSV logs (rejected: no artifacts/lineage); logging inside the harness (rejected: couples concerns, hurts testability).
- **Deliverables.** Logging convention + helper wrapping `cross_validate_oof`.
- **Acceptance criteria.** Every run reproducible from its logged params + seed + data hash.
- **Dependencies.** Stage 3 (`CVResult` views).
- **Expected outputs.** `mlruns/` (local store), registered model.
- **Common pitfalls.** Forgetting the data hash/seed; unfilterable runs (use consistent tags).
- **Transition.** Stage 12 ranks runs directly from MLflow.

## Stage 12 — Model comparison & final selection

- **Objective.** Pick the configuration to ship, honestly accounting for variance.
- **Why it exists.** On a noisy metric, highest mean ≠ best; low variance and simplicity matter.
- **Engineering decisions (planned).** Compare on **post-threshold OOF Macro F1** (mean±std) + per-class F1 + confusion matrices; apply **beat-baselines-beyond-std**; consider a probability-averaging **ensemble** only if confusion matrices show complementary errors; tiebreakers: lower variance, simplicity, calibration.
- **Alternatives considered.** Reflexive ensembling (rejected unless complementary); picking on mean alone (rejected).
- **Deliverables.** Comparison table (from MLflow) + documented selection.
- **Acceptance criteria.** Selected model beats both baselines beyond std; decision recorded.
- **Dependencies.** Stages 9–11.
- **Expected outputs.** Chosen pipeline + threshold rule.
- **Common pitfalls.** Ignoring variance; ensembling correlated models.
- **Transition.** Selected config refit on all data (Stage 13).

## Stage 13 — Final fit & inference

- **Objective.** Refit the chosen pipeline on all train data; predict test under frozen thresholds.
- **Why it exists.** CV estimates performance; the shipped model uses all data; inference must replay the identical transform chain.
- **Engineering decisions (planned).** Refit full pipeline on 100% train (locked config, seed); apply **frozen Stage-10 thresholds** via `decide()`; persist pipeline + thresholds as one versioned artifact.
- **Alternatives considered.** Re-tuning on test (rejected: leakage); separate ad-hoc inference transforms (rejected: train/serve skew).
- **Deliverables.** Test probabilities + final predictions + persisted inference artifact.
- **Acceptance criteria.** Inference reuses the exact `decide()` + thresholds; artifact reloads and reproduces.
- **Dependencies.** Stages 10, 12.
- **Expected outputs.** `artifacts/model.pkl`, test predictions.
- **Common pitfalls.** Train/serve preprocessing mismatch; re-deriving thresholds.
- **Transition.** Predictions formatted into a submission (Stage 14).

## Stage 14 — Submission generation & sanity checks

- **Objective.** Produce and verify the submission file before it leaves the machine.
- **Why it exists.** Format/distribution bugs are common and silently costly.
- **Engineering decisions (planned).** Confirm format against the real `sample_submission.csv` (expected `ID,target`); assert row count 3,200, every test ID once, valid labels; **predicted-distribution sanity check** (minorities present but not collapsed/over-predicted).
- **Alternatives considered.** Trusting an unchecked file (rejected).
- **Deliverables.** Validated `submissions/submission.csv` + sanity-check log.
- **Acceptance criteria.** All assertions pass; distribution plausible.
- **Dependencies.** Stage 13.
- **Expected outputs.** `submissions/submission.csv`.
- **Common pitfalls.** Column/label format mismatch; all-class3 collapse from a threshold bug.
- **Transition.** Submission traced to code/config/seed/hash (Stage 15).

## Stage 15 — Reproducibility & handoff (MLOps)

- **Objective.** Guarantee any result regenerates bit-for-bit; enable clean handover.
- **Why it exists.** Reproducibility turns an experiment into an asset.
- **Engineering decisions (planned).** Pinned env + global seed + logged data hash; one config-driven command train→CV→threshold→inference→submission; every submission traced to commit + config + seed + hash; separate train/inference artifacts; optional **DVC** for data/artifact versioning.
- **Alternatives considered.** Manual reproduction (rejected: error-prone).
- **Deliverables.** Reproducible repo + docs (this set) + README run guide.
- **Acceptance criteria.** Fresh clone reproduces `submission.csv` from code + config + seed + data hash.
- **Dependencies.** All stages.
- **Expected outputs.** Self-contained repository.
- **Common pitfalls.** Unpinned deps; undocumented manual steps.
- **Transition.** Project complete / maintainable.

---

## Critical path

Stages **3 → 7 → 10** carry the most Macro-F1 leverage (harness → class weights → thresholds). Feature engineering (5) and the model zoo (8–9) matter less than they feel like they should: signal is concentrated in ~4 features, so wins come from honest measurement and the right minority-class operating point.
