# ENGINEERING DECISIONS

A decision log (lightweight ADRs). Each entry: the decision, why, rejected
alternatives, trade-offs, risks, future considerations. Cross-reference:
`../PROJECT_ROADMAP.md` (stage context), `ARCHITECTURE.md` (how it's wired).

---

## D1 — Macro F1 drives the entire design

- **Decision.** Treat minority-class performance (class1=93, class2=191) as the objective; class3 (91.1%) is near-free.
- **Why.** Macro F1 averages per-class F1 equally; the score is decided by the rare classes.
- **Rejected.** Optimizing/monitoring accuracy — a class3-only model scores 91% accuracy but Macro F1 ≈ 0.32.
- **Trade-offs.** We accept some class3 misclassification (pulled into minorities) to raise minority recall.
- **Risks.** Over-fitting to 93 class1 rows; noisy minority metrics.
- **Future.** Re-weighting/thresholds (D8) are where this is operationalized.

## D2 — Repeated Stratified K-Fold (5×3)

- **Decision.** `RepeatedStratifiedKFold(5, 3, seed=42)` = 15 folds; report mean ± std.
- **Why.** Stratification keeps the 91/6/3 ratio in every fold (~18 class1/fold); repetition averages split luck; std distinguishes real gains from noise.
- **Rejected.** Holdout (too few minorities); non-repeated K-Fold (noisier — repeats are cheap); 10-fold (~9 class1/fold, unstable); GroupKFold (no group key); TimeSeriesSplit (no temporal axis).
- **Trade-offs.** 15× compute vs a single fit — acceptable on 3,200 rows; HPO may drop repeats to 2 for speed.
- **Risks.** 57 label-consistent duplicates may slightly inflate optimism (≈1.8% of rows; negligible).
- **Future.** Bump `n_repeats` to 5 for final comparison (Stage 12).

## D3 — Leakage-safe pipelines (fold-scoped fitting)

- **Decision.** The harness accepts an **unfitted** pipeline and `clone()`s + fits it inside each fold; it never preprocesses.
- **Why.** Any statistic learned from data (scaler means, encoders, resamplers, calibrators) must be fit on training folds only.
- **Rejected.** Pre-scaling/pre-resampling the full dataset (the classic, silent leak that inflates CV).
- **Trade-offs.** Slightly more work per fold; pipelines must be sklearn-compatible.
- **Risks.** A future stage adding global preprocessing would reintroduce leakage — guard in review.
- **Future.** `imbalanced-learn` Pipeline for in-fold resampling (Stage 7).

## D4 — Validated data contract before anything (Stage 1)

- **Decision.** `load_data()` asserts shape, missing, labels, ID disjointness, binaries ⊆ {0,1}, dtypes, no train-rows-in-test; emits a SHA-256 hash.
- **Why.** Corrupt/schema-drifted input must fail loudly, never flow downstream.
- **Rejected.** Print-and-eyeball checks (don't halt); `nunique()<=2` for "binary" (accepts {0,7}).
- **Trade-offs.** A few seconds and strictness vs silent risk — strictness wins.
- **Risks.** Over-strict asserts could block legitimate schema evolution — change the `Schema` deliberately.
- **Future.** Extract assertions into unit tests (Stage 15).

## D5 — `f19` dropped via constant-in-test rule

- **Decision.** Drop `f19` because it is constant (all-zero) in the test set.
- **Why.** A feature with no variation in test cannot influence any test prediction; stronger than a train-side variance threshold.
- **Rejected.** Train-side near-zero-variance threshold (arbitrary cutoff); keeping it (pure noise, 1 positive in train).
- **Trade-offs.** None material.
- **Risks.** If test changes, re-evaluate. The rule generalizes: any future constant-in-test feature is dropped.

## D6 — Cramér's V over point-biserial; guarded chi-square (Stage 2)

- **Decision.** Measure binary↔target association with **Cramér's V**; flag chi-square unreliable when min expected cell < 5.
- **Why.** Point-biserial needs a continuous variable; applying it to an ordinally-encoded *nominal* target is invalid and order-dependent. Chi-square asymptotics fail for ultra-sparse binaries (e.g. f7=16 positives) — 10 of the 14 analyzed binaries are flagged (f19, with 1 positive, is dropped before this analysis).
- **Rejected.** Point-biserial; trusting raw chi-square p-values.
- **Trade-offs.** Cramér's V is an association magnitude, not a signed correlation — acceptable for a nominal target.
- **Future.** Fisher's exact for the flagged sparse features if needed.

## D7 — Drift judged by effect size, not p-value (Stage 2)

- **Decision.** Use the KS **statistic** with tiers (negligible <0.05, small <0.10, moderate <0.20, large ≥0.20); flag moderate+.
- **Why.** At n=3,200 any tiny shift yields a near-zero KS p-value; effect size is the honest signal. Finding: f2 large (0.278), f10/f14/f20 moderate, f9 small, f1 negligible.
- **Rejected.** `p < 0.05` verdict (flags everything; an earlier draft did this and was corrected).
- **Risks.** The strongest features (f10/f14/f2) also drift — a real generalization risk.
- **Future.** Monitor these in Stages 4–5; consider robustness checks or down-weighting if test performance lags CV.

## D8 — Dedicated decision-threshold optimization (Stage 10)

- **Decision.** Optimize a per-class multiplier vector used by `decide()` on pooled OOF; reuse it verbatim at inference.
- **Why.** Under imbalance the macro-F1-optimal operating point differs substantially from argmax — often the single largest gain.
- **Rejected.** argmax-only (leaves Macro F1 on the table); per-fold thresholds (noisier on tiny class1); tuning on the applied data (leakage).
- **Trade-offs.** Thresholds tuned on ~93 class1 OOF rows can overfit → validate on a held-out repeat; prefer the simplest effective rule.
- **Future.** Optional in-fold calibration (isotonic/Platt) to stabilize threshold transfer.

## D9 — One decision seam shared across CV, tuning, inference

- **Decision.** `decide(proba, classes, thresholds)` is the only place probabilities become labels.
- **Why.** Prevents train/serve skew — the operating point cannot drift between CV, Stage 10, and Stage 13.
- **Rejected.** Separate argmax in CV and ad-hoc thresholding at inference.
- **Trade-offs.** None; it is also the seam Stage 10 optimizes.

## D10 — MLflow for experiment tracking (Stage 11)

- **Decision.** MLflow (local file store) wraps the pure harness; nested runs for folds/HPO; register the final model.
- **Why.** A noisy metric + many small experiments make memory-based comparison unreliable; we need params/metrics/artifacts/lineage with the data hash.
- **Rejected.** CSV logs (no artifacts/lineage); logging inside the harness (couples concerns, hurts testability).
- **Trade-offs.** Extra dependency and a logging convention to maintain.
- **Future.** Pair with DVC (D12) for full data+code+experiment lineage.

## D11 — Repository-relative paths, env-overridable

- **Decision.** Default `DATA_DIR`/`ARTIFACTS_DIR` to repo-relative; override with environment variables.
- **Why.** The repo must run unchanged locally, on Kaggle (`/kaggle/input/...`), and inside Cowork/Code.
- **Rejected.** Hardcoded absolute paths (non-portable; the original notebook hardcoded `/kaggle/input`).
- **Trade-offs.** Callers on Kaggle must set env vars — documented in README/ARCHITECTURE.

## D12 — Modular architecture (src/ over notebook-only)

- **Decision.** All logic in importable `src/` modules; notebooks call them.
- **Why.** Reusability, testability, leakage control, and clean handoff to Cowork/Code.
- **Rejected.** Notebook-only project (duplicated logic, leak-prone, hard to test).
- **Trade-offs.** Slightly more upfront structure.
- **Future.** Add unit tests + CI (Stage 15).

## D13 — Local development + Kaggle/Cowork execution

- **Decision.** Develop locally; execute the same code on Kaggle or inside Cowork/Code by overriding paths.
- **Why.** One codebase, multiple runtimes; no environment-specific forks.
- **Rejected.** Kaggle-notebook-first development (the original anti-pattern).
- **Trade-offs.** Must keep dependencies installable in each runtime (pin versions; some libs Kaggle-preinstalled).
