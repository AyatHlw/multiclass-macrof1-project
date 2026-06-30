"""
Stage 3 — Validation strategy (the evaluation backbone).

A single, side-effect-free harness that every later stage measures against:

  cross_validate_oof(estimator, X, y)  ->  CVResult

It runs RepeatedStratifiedKFold, fits a *fresh clone* of the pipeline inside each
fold (so all preprocessing/resampling/calibration is leakage-safe by construction),
and returns per-fold Macro F1 (mean +/- std), per-class F1, an aggregated confusion
matrix, and the averaged OOF probability matrix that Stages 10/12/13 consume.

Forward-compatibility:
  * Stage 4  (preprocessing) / Stage 8 (models): pass any sklearn-compatible
    Pipeline; the harness clones and fits it per fold and never touches the data.
  * Stage 7  (imbalance): class weights live in the estimator; resampling lives in
    an imblearn Pipeline step -- both are fold-scoped automatically.
  * Stage 9  (HPO): call this harness inside the search; reuse `make_splitter`
    for identical folds across trials.
  * Stage 10 (threshold tuning): operates on `CVResult.oof_proba` via `decide()`.
  * Stage 11 (MLflow): log `CVResult.to_params_dict()` / `to_metrics_dict()` and
    the OOF/confusion artifacts -- the harness itself logs nothing.
  * Stage 13 (inference): reuse the *same* `decide()` with tuned thresholds.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold

try:
    from .config import CV, CVConfig
except ImportError:  # pragma: no cover
    from config import CV, CVConfig


# --------------------------------------------------------------------------- #
# Decision seam — one code path for CV, threshold tuning, and inference
# --------------------------------------------------------------------------- #
def decide(proba: np.ndarray, classes: np.ndarray,
           thresholds: np.ndarray | None = None) -> np.ndarray:
    """
    Map a probability matrix to hard labels.

    Default (thresholds=None) is plain argmax -- the model's natural operating
    point. With a per-class threshold/multiplier vector, the decision becomes
    argmax(proba / thresholds): a smooth re-weighting that always returns a valid
    class. Stage 10 optimizes `thresholds` for Macro F1; Stage 13 reuses it.
    """
    if thresholds is None:
        idx = proba.argmax(axis=1)
    else:
        thresholds = np.asarray(thresholds, dtype=float)
        if thresholds.shape[0] != proba.shape[1]:
            raise ValueError("thresholds length must equal number of classes")
        idx = (proba / thresholds).argmax(axis=1)
    return classes[idx]


def evaluate_proba(y_true: np.ndarray, proba: np.ndarray, classes: np.ndarray,
                   thresholds: np.ndarray | None = None) -> dict:
    """Macro F1 / per-class F1 / confusion matrix for a proba matrix + decision rule.
    Stage 10 calls this repeatedly while tuning `thresholds`."""
    y_pred = decide(proba, classes, thresholds)
    return {
        "macro_f1": float(f1_score(y_true, y_pred, labels=classes,
                                   average="macro", zero_division=0)),
        "per_class_f1": dict(zip(classes, f1_score(
            y_true, y_pred, labels=classes, average=None, zero_division=0))),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=classes),
        "y_pred": y_pred,
    }


# --------------------------------------------------------------------------- #
# Splitter factory — shared across stages so folds are identical everywhere
# --------------------------------------------------------------------------- #
def make_splitter(cv: CVConfig = CV) -> RepeatedStratifiedKFold:
    return RepeatedStratifiedKFold(
        n_splits=cv.n_splits, n_repeats=cv.n_repeats, random_state=cv.seed)


# --------------------------------------------------------------------------- #
# Result container
# --------------------------------------------------------------------------- #
@dataclass
class CVResult:
    classes: np.ndarray                 # canonical class order (proba columns follow this)
    per_fold_macro_f1: np.ndarray       # shape (n_folds,)
    per_fold_per_class_f1: np.ndarray   # shape (n_folds, n_classes)
    oof_proba: np.ndarray               # shape (n_samples, n_classes), repeat-averaged
    oof_pred: np.ndarray                # argmax labels from oof_proba
    y_true: np.ndarray                  # aligned to X row order
    confusion_matrix: np.ndarray        # from oof argmax, sums to n_samples
    cv: CVConfig
    fit_seconds: float

    # ---- headline metrics ------------------------------------------------ #
    @property
    def macro_f1_mean(self) -> float:
        return float(self.per_fold_macro_f1.mean())

    @property
    def macro_f1_std(self) -> float:
        return float(self.per_fold_macro_f1.std())

    @property
    def per_class_f1_mean(self) -> dict:
        return dict(zip(self.classes, self.per_fold_per_class_f1.mean(axis=0)))

    @property
    def oof_macro_f1(self) -> float:
        """Pooled Macro F1 on the repeat-averaged OOF argmax (what Stage 10 starts from)."""
        return float(f1_score(self.y_true, self.oof_pred, labels=self.classes,
                              average="macro", zero_division=0))

    # ---- MLflow-friendly views (Stage 11 logs these) --------------------- #
    def to_params_dict(self) -> dict:
        return {"cv_n_splits": self.cv.n_splits, "cv_n_repeats": self.cv.n_repeats,
                "cv_seed": self.cv.seed, "n_classes": len(self.classes)}

    def to_metrics_dict(self) -> dict:
        m = {"macro_f1_mean": self.macro_f1_mean, "macro_f1_std": self.macro_f1_std,
             "oof_macro_f1": self.oof_macro_f1}
        for c, v in self.per_class_f1_mean.items():
            m[f"f1_{c}_mean"] = float(v)
        return m

    def summary(self) -> str:
        lines = [f"Macro F1 : {self.macro_f1_mean:.4f} +/- {self.macro_f1_std:.4f}"
                 f"  (pooled OOF {self.oof_macro_f1:.4f})",
                 f"folds    : {self.cv.n_splits}x{self.cv.n_repeats}={self.cv.n_folds}"
                 f" | fit {self.fit_seconds:.1f}s",
                 "per-class F1 (mean): " +
                 ", ".join(f"{c}={v:.4f}" for c, v in self.per_class_f1_mean.items()),
                 "confusion (rows=true, cols=pred), order "
                 + str([str(c) for c in self.classes]) + ":",
                 str(self.confusion_matrix)]
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Core harness
# --------------------------------------------------------------------------- #
def _aligned_proba(estimator, X_val: pd.DataFrame, classes: np.ndarray) -> np.ndarray:
    """Reorder predict_proba columns to the canonical class order."""
    proba = estimator.predict_proba(X_val)
    est_classes = list(estimator.classes_)
    order = [est_classes.index(c) for c in classes]
    return proba[:, order]


def cross_validate_oof(estimator, X: pd.DataFrame, y: pd.Series,
                       cv: CVConfig = CV, fit_params: dict | None = None,
                       verbose: bool = True) -> CVResult:
    """
    Leakage-safe repeated stratified CV producing OOF probabilities + Macro-F1 metrics.

    `estimator` must be an UNFITTED sklearn-compatible pipeline exposing
    predict_proba; it is cloned and fit fresh inside every fold.
    """
    if not hasattr(estimator, "predict_proba"):
        raise TypeError("estimator must expose predict_proba (needed for Macro F1 + thresholds)")

    X = X.reset_index(drop=True)
    y = pd.Series(np.asarray(y)).reset_index(drop=True)
    classes = np.array(sorted(y.unique()))
    k, n = len(classes), len(y)
    fit_params = fit_params or {}

    splitter = make_splitter(cv)
    proba_sum = np.zeros((n, k), dtype=float)
    seen = np.zeros(n, dtype=int)
    fold_macro, fold_pcf1 = [], []

    t0 = time.perf_counter()
    for fold, (tr, va) in enumerate(splitter.split(X, y)):
        est = clone(estimator)
        est.fit(X.iloc[tr], y.iloc[tr], **fit_params)
        proba = _aligned_proba(est, X.iloc[va], classes)

        proba_sum[va] += proba
        seen[va] += 1

        y_pred = decide(proba, classes)              # natural argmax decision
        y_va = y.iloc[va].values
        fold_macro.append(f1_score(y_va, y_pred, labels=classes,
                                   average="macro", zero_division=0))
        fold_pcf1.append(f1_score(y_va, y_pred, labels=classes,
                                  average=None, zero_division=0))
    fit_seconds = time.perf_counter() - t0

    # OOF integrity: every row predicted exactly n_repeats times
    assert (seen == cv.n_repeats).all(), \
        f"OOF coverage broken: counts in {sorted(set(seen.tolist()))}, expected {cv.n_repeats}"

    oof_proba = proba_sum / seen[:, None]
    oof_pred = decide(oof_proba, classes)
    cm = confusion_matrix(y.values, oof_pred, labels=classes)

    result = CVResult(
        classes=classes,
        per_fold_macro_f1=np.array(fold_macro),
        per_fold_per_class_f1=np.vstack(fold_pcf1),
        oof_proba=oof_proba,
        oof_pred=oof_pred,
        y_true=y.values,
        confusion_matrix=cm,
        cv=cv,
        fit_seconds=fit_seconds,
    )
    if verbose:
        print(result.summary())
    return result


if __name__ == "__main__":
    # Smoke test (NOT a Stage 6 baseline): proves the harness integrates with a
    # real sklearn Pipeline end-to-end and that OOF integrity holds.
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    from config import TRAIN_PATH, TEST_PATH, set_global_seed
    from data import load_data

    set_global_seed()
    b = load_data(TRAIN_PATH, TEST_PATH, verbose=False)
    X = b.X_train[b.model_feats]

    pipe = Pipeline([("scaler", StandardScaler()),
                     ("clf", LogisticRegression(max_iter=2000,
                                                class_weight="balanced"))])
    res = cross_validate_oof(pipe, X, b.y_train)
    print("\nOOF proba shape:", res.oof_proba.shape,
          "| classes:", [str(c) for c in res.classes])
    print("metrics dict   :", {k: round(v, 4) for k, v in res.to_metrics_dict().items()})
