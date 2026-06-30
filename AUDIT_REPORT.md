# Project Audit & Production-Readiness Review

**Project:** Multi-Class Classification — Macro F1
**Reviewer role:** Senior ML Engineer (pre-Stage-4 readiness review)
**Date:** 2026-06-30
**Scope:** Inspect, verify, validate, and report. No code was modified. No Stage 4 work was started.

---

## Verdict

**The project PASSES with conditions.** Stages 0–3 are well-engineered, internally consistent, and the implemented logic is reproducible (Stage 1 re-runs to the documented `data_hash = c110de3bd47d6ddc`). The documentation set is unusually disciplined and matches the code. There are **no Critical defects in completed-stage logic.**

However, several items should be resolved **before the first GitHub commit and before Stage 4**:

- The environment could not be fully validated in the audit sandbox (no PyPI access), and `requirements.txt` mixes hard pins with unpinned packages in a way that risks install conflicts.
- The repository is **not yet a git repository** and has **no `.gitignore`**.
- Minor documentation drift (one statistic miscounted) and minor dead code.

None of these block the *correctness* of Stages 0–3; they block *clean handoff, reproducibility guarantees, and GitHub/Kaggle portability*.

---

## Issue severity legend

- **Critical** — must fix before proceeding; breaks correctness, reproducibility, or a stated guarantee.
- **Warning** — should fix before commit/Stage 4; real risk but not breaking today.
- **Suggestion** — quality/maintainability improvement.
- **Information** — noted for awareness; often already tracked as planned work.

---

## 1. Repository Status

Structure is clean and matches `ARCHITECTURE.md` almost exactly: `data/`, `src/`, `notebooks/`, `artifacts/`, `docs/`, plus the three root markdown files and `requirements.txt`. Modules are placed correctly, imports are correct (each module uses a `try/except` relative-import shim so it runs both as `python src/x.py` and as `from x import …`). No duplicated logic between notebook and `src/` — the notebook imports from `src/`. No obsolete files, no stray `__pycache__`, no checkpoints committed.

- **[Suggestion] Double-nested project folder.** The selected folder `multiclass-macrof1-project/` contains a second `multiclass-macrof1-project/` which is the real repo root. When you `git init`, do it in the **inner** folder so the repo root is the project root, not the wrapper.
- **[Information] `data/train.csv` + `data/test.csv` (~0.5 MB) are committed.** Fine for an initial GitHub push, but this is the data you plan to move to DVC (Stage 15). Decide the boundary before the first commit to avoid rewriting history later.

## 2. Documentation Status

Excellent and authoritative. `README`, `PROJECT_ROADMAP`, `PROJECT_STATE`, and the three `docs/` files form a coherent, cross-referenced set. The roadmap's "verified dataset facts" match the committed `artifacts/eda_conclusions.json`: imbalance (class3 91.125% / class2 5.969% / class1 2.906%, 93 class1 rows), MI ranking (f10 0.282 > f14 0.140 > f9 0.114 > f2 0.096), drop list (`f19`, constant in test), 57 label-consistent duplicates, and the data hash all line up.

- **[Warning] Statistic miscount: "10/15 binaries flagged chi-square-unreliable."** Stated in `PROJECT_ROADMAP.md` (Stage 2 acceptance) and `ENGINEERING_DECISIONS.md` (D6). The artifact analyzes **14** binaries (f19 is dropped before binary analysis), of which **10** are unreliable. So it is **10 of 14 analyzed**, not 10/15. Reword to "10 of the 14 analyzed binaries (f19 excluded as dropped)."
- **[Suggestion] Drift feature list inconsistency.** ROADMAP Stage 4 says "Flag f2/f10/f14 drift," but the artifact verdict and every other document flag **f2, f10, f14, and f20**. Add `f20` in the Stage 4 text for consistency.
- **[Information] README run instructions assume cwd = repo root** (notebook does `sys.path.append("src")`). True as documented, but see §6.

## 3. Architecture Status

Sound and well-reasoned. The design principles (single source of truth, data-contract-first, leakage-safe by construction, one `decide()` seam, pure core + thin side-effects, artifacts-as-contracts, reproducibility) are actually realized in code, not just asserted:

- `config.py` centralizes seed/paths/schema/CV — no magic numbers elsewhere (verified).
- `data.py` enforces a hard data contract before anything flows downstream.
- `eda.py` writes a machine-readable contract (`eda_conclusions.json`) that Stage 4 will consume instead of hardcoded literals.
- `validation.py` is genuinely leakage-safe: it clones the estimator **inside each fold** and never preprocesses outside the fold; the `decide()` seam is shared by CV, threshold tuning (Stage 10), and inference (Stage 13), preventing train/serve skew.

No architectural violations found.

## 4. Environment Status

- **[Warning] Environment not fully validatable here; `requirements.txt` pinning is risky.** The audit sandbox has no PyPI access, so a clean `pip install -r requirements.txt` could not be executed end-to-end. The pins are very aggressive (`pandas==3.0.2`, `numpy==2.4.4`, `scipy==1.17.1`, `scikit-learn==1.8.0`, `matplotlib==3.10.8`). Two concrete risks:
  1. **Mixed pinning policy.** Core libs are hard-pinned while `jupyter` and `imbalanced-learn` are unpinned. `imbalanced-learn` is tightly coupled to a specific scikit-learn range; an unpinned `imbalanced-learn` resolved at Stage 7 may demand a different scikit-learn than the pinned `1.8.0`, producing a resolver conflict. Pin `imbalanced-learn` (and `jupyter`) to versions known-compatible with the pinned scikit-learn.
  2. **Kaggle/Colab compatibility.** Those platforms ship their own pinned scientific stack; forcing `pandas==3.0` there can conflict or trigger long reinstalls. See §8.
- **[Information] No `.venv` is committed (correct)** — virtualenvs should never be committed. But there is also no recorded evidence (e.g., a lock file) of the exact resolved environment. Consider `pip freeze > requirements.lock` once a clean install is confirmed, for true reproducibility.
- **[Information] No VS Code configuration present** (`.vscode/`). Not required, but a `settings.json` pinning the interpreter to `.venv` and a `python.analysis` config would help the "another engineer clones and runs" goal.
- **[Information] Python.** Audit ran on CPython 3.10.12; the code uses `from __future__ import annotations` and `X | None` hints guarded by it, so 3.9+ is fine. Consider stating a supported Python range in the README.

## 5. Execution Status

| Stage | Command | Result |
|------|---------|--------|
| 1 — data contract | `python src/data.py` | **PASS.** Prints "data contract PASSED", `data_hash = c110de3bd47d6ddc`, 6 continuous / 15 binary, drop `['f19']`, 20 model features, 57 label-consistent duplicates — exactly matching the documented acceptance criteria. Re-ran twice: identical hash (deterministic). |
| 2 — EDA conclusions | `python src/eda.py` | **Not executed** (scipy + scikit-learn unavailable in the audit sandbox; PyPI blocked). Statically verified: module compiles, seed is set, logic matches the committed artifact, and the committed `eda_conclusions.json` is internally consistent with all documented claims. |
| 3 — CV harness | `python src/validation.py` | **Not executed** (scikit-learn unavailable). Statically verified: compiles; OOF-integrity assertion (`seen == n_repeats`), per-fold cloning, and canonical-class-column alignment are correctly implemented. |

- **[Information] Reproducibility anchors verified where runnable.** The data hash reproduced bit-for-bit on `pandas 2.3.3` (i.e., not even the pinned `pandas 3.0.2`), which is reassuring: the integrity hash is stable across at least pandas 2.3→3.0. Stage 1 is fully reproducible.
- **[Information] Cross-version reproducibility caveat for Stage 2.** `mutual_info_classif` (kNN-based, seeded) and SciPy p-values can differ in low-order digits across library versions. Within a fixed, pinned environment the artifact is deterministic; the `data_hash` (not the floats) is the reliable cross-environment anchor. This is by design and acceptable.
- **[Warning] The audit could not independently re-run Stages 2–3.** Recommend the owner run `python src/eda.py && python src/validation.py` in the real `.venv` and confirm: artifact regenerates identically, and the LogReg smoke test prints Macro F1 ≈ 0.90 with OOF integrity holding. (Logic review found nothing that would prevent this.)

## 6. Code Quality Status

High. Type hints throughout, dataclass result containers with computed properties, MLflow-ready metric dicts, docstrings stating the stage and contract, no blanket warning suppression. Specific findings:

- **[Suggestion] Dead imports.** `from dataclasses import dataclass, field` appears in `config.py`, `data.py`, and `validation.py`, but `field` is never used in any of them. Remove `field` from those three imports.
- **[Suggestion] Notebook portability.** `notebooks/eda_stage2_improved.ipynb` does `sys.path.append("src")`, which only resolves when the working directory is the repo root. If a user opens it from inside `notebooks/`, the import fails. Make it robust, e.g. `sys.path.append(os.path.join("..","src"))` with a fallback, or compute the path from `__file__`-equivalent logic.
- **[Information] Notebook has no saved outputs.** Good for clean diffs; means EDA charts won't render on GitHub without execution. Acceptable — decide intentionally.
- **No hidden bugs, dead code paths, incorrect abstractions, or performance issues found** in the four modules. No data-leakage paths: every fit-on-data operation is fold-scoped. Statistical choices are correct and defended (Cramér's V over point-biserial for a nominal target; guarded chi-square; effect-size drift over p-values; repeated stratified CV with mean±std for a noisy minority metric).

## 7. Git Readiness

- **[Warning] Not a git repository yet.** No `.git/` exists. `git init` (in the inner project root) is the first step.
- **[Critical for GitHub, see §8] No `.gitignore`.** Must be added before the first commit to avoid committing `__pycache__/`, `*.pyc`, `.venv/`, `.ipynb_checkpoints/`, and future `mlruns/`. (Classified Critical specifically in the GitHub-readiness context below; today nothing junk is staged because nothing has run in-tree.)
- **[Information] Working tree is otherwise clean** — no generated junk currently present.

## 8. GitHub Readiness

- **[Critical] Add a `.gitignore` before the first push.** Minimum contents:
  ```
  __pycache__/
  *.py[cod]
  .venv/
  .ipynb_checkpoints/
  mlruns/
  .DS_Store
  artifacts/*.pkl
  submissions/
  ```
  Keep `artifacts/eda_conclusions.json` tracked (it is a contract); ignore large/binary artifacts (models, OOF matrices) that arrive later.
- **[Suggestion] Decide the data-in-git policy now.** Committing `data/*.csv` is acceptable initially but conflicts with the planned DVC move; if DVC is certain, add `data/*.csv` to `.gitignore` and track `.dvc` pointers from the start to avoid a history rewrite.
- **[Suggestion] Add a license and a top-level `.python-version` or supported-version note** for a clean public repo.

## 9. Kaggle Readiness

Good portability foundation: paths are repo-relative and env-overridable (`DATA_DIR`, `TRAIN_FILE`, `TEST_FILE`, `ARTIFACTS_DIR`, `SUBMISSION_FILE`), the notebook has **no** hardcoded `/kaggle/input` path, and the README documents the override workflow and writing to `/kaggle/working/submission.csv`.

- **[Warning] Dependency pins vs Kaggle's preinstalled stack.** Kaggle kernels ship a fixed scientific stack; forcing `pandas==3.0.2`/`scikit-learn==1.8.0` may conflict or require slow reinstalls, and could change `mutual_info_classif`/hash behavior versus local. Recommend a Kaggle-specific install path (only install what Kaggle lacks, e.g. `imbalanced-learn`) rather than applying the full pinned `requirements.txt`.
- **[Information] `sample_submission.csv` absent** (acknowledged in docs). Submission format is assumed `ID,target`; confirm against the real file before Stage 14.
- **[Information] `src/` import on Kaggle** is documented (attach repo as dataset or copy `src/` + `sys.path.append`). Works.

## 10. MLflow Readiness

Well-prepared, nothing implemented yet (by design — Stage 11).

- **Already prepared:** the harness is pure/side-effect-free; `CVResult` exposes `to_params_dict()` and `to_metrics_dict()`; `data_hash` and `seed` are available to log; the architecture documents nested-run and registry conventions.
- **Missing (expected):** `mlflow` not installed/pinned; no logging wrapper; no `mlruns/` store; Stages 0–3 results were printed, not logged.
- **Recommendation:** when MLflow lands, add a thin wrapper around `cross_validate_oof` (don't log inside the harness), and start logging the Stage 6 baselines early as the docs already advise. Add `mlruns/` to `.gitignore` now.

## 11. DVC Readiness

Compatible with the planned Stage 15 integration. `data/` is treated as immutable and is never written by code; `artifacts/` cleanly separates generated outputs; the `data_hash` gives a content anchor that complements DVC lineage. A `load → eda → cv → threshold → infer → submission` `dvc.yaml` maps naturally onto the module boundaries.

- **[Suggestion] One decision to make before first commit (see §8):** whether `data/*.csv` is git-tracked or DVC-tracked, to avoid a later history rewrite. No code changes are needed for DVC compatibility.

## 12. Roadmap Consistency

Strong. `PROJECT_STATE.md`, `README` progress table, and `PROJECT_ROADMAP.md` agree: **Stages 0–3 complete, Stage 4 (preprocessing) next.** Completed-stage acceptance criteria match the artifacts and the Stage 1 run. The only inconsistencies are the two documentation nits in §2 (10/15 vs 10/14; f20 omitted in one Stage-4 sentence). No contradictions between documents on status, architecture, or invariants.

## 13. Known Issues (consolidated)

| # | Severity | Area | Issue |
|---|----------|------|-------|
| 1 | **Critical (GitHub)** | Git | No `.gitignore`; repo not initialized — add before first commit. |
| 2 | **Warning** | Env | `requirements.txt`: mixed pin policy (core pinned, `imbalanced-learn`/`jupyter` unpinned) risks a scikit-learn resolver conflict at Stage 7; clean install unverifiable in audit sandbox. |
| 3 | **Warning** | Kaggle | Aggressive pins may conflict with Kaggle's preinstalled stack. |
| 4 | **Warning** | Execution | Stages 2–3 not re-run in audit (no scipy/scikit-learn here); owner should re-run in `.venv`. |
| 5 | **Warning** | Docs | "10/15 binaries unreliable" should be "10 of 14 analyzed." |
| 6 | **Suggestion** | Code | Dead `field` import in `config.py`, `data.py`, `validation.py`. |
| 7 | **Suggestion** | Code | Notebook `sys.path.append("src")` breaks if run from `notebooks/`. |
| 8 | **Suggestion** | Structure | Double-nested `multiclass-macrof1-project/` folder; init git in the inner root. |
| 9 | **Suggestion** | Docs | ROADMAP Stage 4 drift list omits `f20`. |
| 10 | **Information** | Data | `sample_submission.csv` missing (Stage 14 blocker, acknowledged). |
| 11 | **Information** | MLOps | No MLflow/tests/CI yet (planned, acknowledged tech debt). |

## 14. Recommendations (priority order)

1. **Before any commit:** add `.gitignore`, `git init` in the inner project root, fix the two doc nits (#5, #9), remove dead `field` imports (#6).
2. **Before Stage 4:** create and verify the real `.venv` from `requirements.txt`; pin `imbalanced-learn` and `jupyter` to scikit-learn-compatible versions; run `python src/eda.py && python src/validation.py` and confirm the artifact regenerates and the smoke test prints Macro F1 ≈ 0.90.
3. **Generate `requirements.lock`** (`pip freeze`) from the verified env for true reproducibility.
4. **Decide data-tracking boundary** (git vs DVC) now to avoid history rewrites later.
5. **Harden the notebook path** (#7) for portability.
6. **Acquire `sample_submission.csv`** and confirm the `ID,target` format assumption.

## 15. Risk Assessment

- **Reproducibility risk: Low–Medium.** Stage 1 is verified deterministic; the main residual risk is environment installability/version drift (mitigated by a lock file and a confirmed `.venv`).
- **Leakage risk: Low.** The harness is leakage-safe by construction; the documented invariants explicitly guard against future global preprocessing — enforce this in review at Stage 4/7.
- **Statistical risk: Medium (inherent, well-managed).** 93 class1 / 191 class2 rows make minority metrics noisy and thresholds (Stage 10) prone to overfitting; the design already mitigates via repeated stratified CV, pooled OOF, and held-out-repeat validation. The strongest features (f2 large; f10/f14/f20 moderate) also drift train→test — a real generalization risk to watch against any leaderboard score.
- **Process risk: Low.** Documentation, invariants, and handoff notes are strong enough that another engineer can continue without the original context.

## 16. Next Recommended Action

**Do not start Stage 4 yet.** Apply the §14 priority-1 and priority-2 items (git hygiene + doc/code nits + verified `.venv` + re-run Stages 2–3), then report back. Once the environment is confirmed and the repository is commit-clean, the project is cleared to begin Stage 4 (preprocessing). Awaiting your approval before any change is made.
