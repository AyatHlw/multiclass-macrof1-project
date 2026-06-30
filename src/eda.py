"""
Stage 2 — EDA conclusions (the machine-readable contract downstream stages consume).

Computes the signal summary, drift verdict, and imbalance numbers ONCE and writes
them to artifacts/eda_conclusions.json. Fixes three defects from the original EDA:
  * adds mutual information (direct, model-agnostic signal ranking);
  * guards chi-square with a min-expected-count check (asymptotics invalid when <5);
  * replaces the misused point-biserial (ordinal encoding of a nominal target)
    with Cramer's V, the correct binary x nominal-target association measure.

All signal analysis uses TRAIN ONLY. Test is used solely for feature-level drift.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, kruskal, ks_2samp
from sklearn.feature_selection import mutual_info_classif

try:
    from .config import SCHEMA, ARTIFACTS_DIR, SEED, set_global_seed
    from .data import DataBundle, load_data
except ImportError:  # pragma: no cover
    from config import SCHEMA, ARTIFACTS_DIR, SEED, set_global_seed
    from data import DataBundle, load_data


def cramers_v(confusion: np.ndarray) -> float:
    """Bias-corrected Cramer's V for a contingency table."""
    chi2 = chi2_contingency(confusion)[0]
    n = confusion.sum()
    if n == 0:
        return float("nan")
    phi2 = chi2 / n
    r, k = confusion.shape
    phi2corr = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    rcorr = r - (r - 1) ** 2 / (n - 1)
    kcorr = k - (k - 1) ** 2 / (n - 1)
    denom = min(rcorr - 1, kcorr - 1)
    return float(np.sqrt(phi2corr / denom)) if denom > 0 else float("nan")


def build_conclusions(b: DataBundle, X_test: pd.DataFrame,
                      schema=SCHEMA, seed: int = SEED) -> dict:
    Xtr, y = b.X_train, b.y_train
    cont = [c for c in b.continuous_feats if c not in b.drop_list]
    binr = [c for c in b.binary_feats if c not in b.drop_list]

    # ---- Imbalance ------------------------------------------------------- #
    counts = y.value_counts()
    imbalance = {
        "counts": {k: int(v) for k, v in counts.items()},
        "percent": {k: round(v * 100, 3) for k, v in y.value_counts(normalize=True).items()},
        "majority_class": counts.idxmax(),
        "minority_class": counts.idxmin(),
    }

    # ---- Mutual information (model-agnostic signal ranking) -------------- #
    feats = cont + binr
    discrete_mask = [f in binr for f in feats]
    mi = mutual_info_classif(Xtr[feats], y, discrete_features=discrete_mask,
                             random_state=seed)
    mi_rank = sorted(({"feature": f, "mi": round(float(m), 5)}
                      for f, m in zip(feats, mi)),
                     key=lambda d: d["mi"], reverse=True)

    # ---- Continuous: Kruskal-Wallis + class-conditional means ------------ #
    kw, class_means = {}, Xtr.groupby(y)[cont].mean()
    for f in cont:
        groups = [Xtr.loc[y == c, f].values for c in counts.index]
        h, p = kruskal(*groups)
        kw[f] = {"H": round(float(h), 3), "p_value": float(f"{p:.3e}"),
                 "significant": bool(p < 0.05)}
    cont_signal = {
        f: {"kruskal_H": kw[f]["H"], "kruskal_p": kw[f]["p_value"],
            "class_means": {c: round(float(class_means.loc[c, f]), 5) for c in counts.index},
            "inter_class_range": round(float(class_means[f].max() - class_means[f].min()), 5)}
        for f in cont
    }

    # ---- Binary: Cramer's V (+ guarded chi-square) ----------------------- #
    bin_signal = {}
    for f in binr:
        ct = pd.crosstab(Xtr[f], y)
        chi2, p, _, expected = chi2_contingency(ct)
        min_expected = float(expected.min())
        reliable = bool(min_expected >= 5)   # asymptotic validity guard
        bin_signal[f] = {
            "cramers_v": round(cramers_v(ct.values), 5),
            "chi2_p": float(f"{p:.3e}"),
            "min_expected_count": round(min_expected, 2),
            "chi2_reliable": reliable,
            "positive_rate": round(float(Xtr[f].mean()), 5),
        }

    # ---- Train vs Test drift (shift verdict) ----------------------------- #
    # At n=3200 the KS p-value is near-zero for any tiny shift, so we judge by
    # EFFECT SIZE (the KS statistic), not significance. Tiers: <0.05 negligible,
    # 0.05-0.10 small, 0.10-0.20 moderate, >0.20 large.
    def _tier(d: float) -> str:
        return ("negligible" if d < 0.05 else "small" if d < 0.10
                else "moderate" if d < 0.20 else "large")

    ks = {}
    for f in cont:
        s, p = ks_2samp(Xtr[f], X_test[f])
        ks[f] = {"ks_stat": round(float(s), 4), "p_value": float(f"{p:.3e}"),
                 "effect": _tier(float(s)), "significant": bool(p < 0.05)}
    bin_drift = {
        f: {"train_rate": round(float(Xtr[f].mean()), 5),
            "test_rate": round(float(X_test[f].mean()), 5),
            "abs_diff": round(abs(float(Xtr[f].mean()) - float(X_test[f].mean())), 5)}
        for f in binr
    }
    flagged = [f for f, v in ks.items() if v["ks_stat"] >= 0.10]  # moderate+
    drift_verdict = ("modest/no material drift (all KS < 0.10)" if not flagged
                     else "moderate+ drift (monitor): "
                          + ", ".join(f"{f}(KS={ks[f]['ks_stat']},{ks[f]['effect']})"
                                      for f in flagged))

    return {
        "data_hash": b.data_hash,
        "seed": seed,
        "feature_type_map": {"continuous": b.continuous_feats, "binary": b.binary_feats},
        "drop_list": b.drop_list,
        "drop_reasons": b.drop_reasons,
        "model_features": b.model_feats,
        "n_duplicate_rows": b.n_duplicate_rows,
        "imbalance": imbalance,
        "signal_ranking_mutual_info": mi_rank,
        "continuous_signal": cont_signal,
        "binary_signal": bin_signal,
        "drift": {"continuous_ks": ks, "binary_rates": bin_drift, "verdict": drift_verdict},
    }


def main():
    set_global_seed()
    from config import TRAIN_PATH, TEST_PATH
    b = load_data(TRAIN_PATH, TEST_PATH, verbose=False)
    concl = build_conclusions(b, b.X_test)
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    out = os.path.join(ARTIFACTS_DIR, "eda_conclusions.json")
    with open(out, "w") as fh:
        json.dump(concl, fh, indent=2)

    print(f"Stage 2 conclusions written -> {out}\n")
    print("Imbalance:", concl["imbalance"]["percent"])
    print("\nTop signal (mutual information):")
    for d in concl["signal_ranking_mutual_info"][:6]:
        print(f"  {d['feature']:<5} {d['mi']:.4f}")
    print("\nDrift verdict:", concl["drift"]["verdict"])
    unreliable = [f for f, v in concl["binary_signal"].items() if not v["chi2_reliable"]]
    print(f"\nBinary features with UNRELIABLE chi-square (min expected <5): {unreliable}")


if __name__ == "__main__":
    main()
