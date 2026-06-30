# Multi-Class Classification — Macro F1

A production-grade, leakage-safe machine-learning pipeline for a **3-class, anonymized
tabular** problem (21 features), optimized for **Macro F1**. Built stage by stage against
an explicit engineering master plan, so it is fully reproducible and self-contained.

> New here? Read in this order: **`PROJECT_STATE.md`** (where we are) →
> **`PROJECT_ROADMAP.md`** (the plan) → **`docs/HANDOFF.md`** (how to continue) →
> **`docs/ARCHITECTURE.md`** / **`docs/ENGINEERING_DECISIONS.md`** (how & why).

## Project overview

- **Task:** supervised multi-class classification, 3 mutually exclusive classes.
- **Metric:** Macro F1 (unweighted mean of per-class F1) — confirmed.
- **Data:** 3,200 train / 3,200 test rows; `ID + f1..f21 + target`. Features are fully
  anonymized (6 continuous, 15 sparse binary); no domain knowledge applies.
- **Core challenge:** severe imbalance — class3 91.1%, class2 6.0%, class1 2.9% (93 rows).
  Under Macro F1 the score is decided by the minorities.

## Competition description

Train on labeled `train.csv`, predict `target` for unlabeled `test.csv`, and submit an
`ID,target` file scored by Macro F1. Features carry no documented meaning, so the approach
is driven entirely by statistical evidence (see `artifacts/eda_conclusions.json`) rather
than domain assumptions.

## Repository structure

```
.
├── README.md  PROJECT_ROADMAP.md  PROJECT_STATE.md  requirements.txt
├── data/        train.csv, test.csv
├── src/         config.py, data.py, eda.py, validation.py
├── notebooks/   eda_stage2_improved.ipynb
├── artifacts/   eda_conclusions.json
└── docs/        ARCHITECTURE.md, ENGINEERING_DECISIONS.md, HANDOFF.md
```

## Installation & environment setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Dependencies are pinned to the versions the project was verified on (pandas 3.0.2,
numpy 2.4.4, scipy 1.17.1, scikit-learn 1.8.0, matplotlib 3.10.8, seaborn 0.13.2).
`imbalanced-learn` is optional until Stage 7; `lightgbm`/`mlflow`/`optuna` are added as
their stages arrive.

## Running the project locally

```bash
python src/data.py        # Stage 1: data contract (asserts integrity; prints hash, feature map, drop list)
python src/eda.py         # Stage 2: regenerate artifacts/eda_conclusions.json
python src/validation.py  # Stage 3: CV harness smoke test (LogReg ~0.90 Macro F1)
jupyter notebook notebooks/eda_stage2_improved.ipynb
```

Paths default to repo-relative `data/` and `artifacts/`, overridable by environment
variables: `DATA_DIR`, `TRAIN_FILE`, `TEST_FILE`, `ARTIFACTS_DIR`, `SUBMISSION_FILE`.

## Running on Kaggle

```python
import os, sys
os.environ["DATA_DIR"]   = "/kaggle/input/<your-dataset>"
os.environ["TRAIN_FILE"] = "train.csv"
os.environ["TEST_FILE"]  = "test.csv"
sys.path.append("/kaggle/input/<repo-as-dataset>/src")  # or copy src/ into the notebook
from data import load_data
from validation import cross_validate_oof
```

Write the final file to `/kaggle/working/submission.csv`. No code changes are needed —
only path overrides. See `docs/ARCHITECTURE.md` → *Kaggle execution workflow*.

## MLflow usage (planned — Stage 11)

The validation harness is pure and returns an MLflow-ready `CVResult`
(`.to_params_dict()`, `.to_metrics_dict()`). A thin wrapper will log params, metrics,
and artifacts (confusion matrix, OOF probabilities, thresholds, fitted pipeline, resolved
config, and the **data hash**) with nested runs for folds/HPO trials, and register the
final model. Until then, results are printed via `CVResult.summary()`.

## Planned DVC integration (Stage 15)

`data/` and large `artifacts/` will be DVC-tracked, with a `dvc.yaml` pipeline
(`load → eda → cv → threshold → infer → submission`) so `dvc repro` regenerates the
submission deterministically. Git stores code + `.dvc` pointers; DVC stores data/artifacts.

## Roadmap progress

| 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|----|----|----|----|----|----|
| ✅ | ✅ | ✅ | ✅ | ⏳ | ◻ | ◻ | ◻ | ◻ | ◻ | ◻ | ◻ | ◻ | ◻ | ◻ | ◻ |

(0 config · 1 load/validate · 2 EDA · 3 validation · 4 preprocessing · 5 features ·
6 baselines · 7 imbalance · 8 models · 9 HPO · 10 thresholds · 11 MLflow · 12 compare ·
13 inference · 14 submission · 15 reproducibility)

## Current project status

**Stages 0–3 complete; Stage 4 (preprocessing) is next.** The validation backbone,
data contract, and EDA conclusions are in place and verified. See `PROJECT_STATE.md` for
the authoritative, always-current status, assumptions, limitations, and technical debt.

## Key findings (from EDA)

- Signal concentrated in `f10 > f14 > f9 > f2` (mutual information); binaries individually ≈ 0.
- `f19` dropped (constant in the test set).
- Train/test drift (effect size): `f2` large, `f10/f14/f20` moderate — and these overlap
  with the strongest features, a generalization risk tracked into Stages 4–5.
- No missing values; no train→test row leakage; 57 label-consistent duplicate rows.

## Future work

- Stage 4–7: leakage-safe preprocessing, gated feature engineering, baselines, imbalance handling.
- Stage 8–10: boosted-tree models, focused HPO, decision-threshold optimization for Macro F1.
- Stage 11–15: MLflow tracking, model comparison/selection, final inference, submission, DVC + reproducibility.

## Design principles (summary)

Single source of truth · data contract first · leakage-safe by construction · one decision
seam (`decide()`) shared by CV/tuning/inference · pure core with thin side-effects ·
artifacts-as-contracts · fully reproducible (seed, pinned deps, data hash). Details in
`docs/ARCHITECTURE.md` and `docs/ENGINEERING_DECISIONS.md`.
