"""
Stage 1 — Data loading & integrity validation.

This is the project's data contract. It loads train/test, ENFORCES the schema
with hard assertions (fail loudly, never silently flow a bad file downstream),
runs structural leakage checks, computes a reproducible data hash, and derives
the feature-type map + drop list that the rest of the pipeline consumes.

Returns a `DataBundle` with: X_train, y_train, X_test, ids_test, plus the
feature map and drop list. Nothing here looks at the target for signal — the
only cross-set comparison is feature-level (no leakage).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import pandas as pd

try:  # support both "python -m src.data" and direct execution
    from .config import SCHEMA, Schema
except ImportError:  # pragma: no cover
    from config import SCHEMA, Schema


# --------------------------------------------------------------------------- #
# Result container
# --------------------------------------------------------------------------- #
@dataclass
class DataBundle:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_test: pd.DataFrame
    ids_test: pd.Series
    binary_feats: list[str]
    continuous_feats: list[str]
    drop_list: list[str]
    drop_reasons: dict[str, str]
    data_hash: str
    n_duplicate_rows: int = 0

    @property
    def model_feats(self) -> list[str]:
        """Features actually fed to a model (after applying the drop list)."""
        return [c for c in (self.continuous_feats + self.binary_feats)
                if c not in self.drop_list]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _hash_frames(*frames: pd.DataFrame) -> str:
    """Order-stable SHA-256 over the raw bytes of each frame, for traceability."""
    h = hashlib.sha256()
    for f in frames:
        h.update(pd.util.hash_pandas_object(f, index=True).values.tobytes())
    return h.hexdigest()[:16]


def _infer_feature_types(train: pd.DataFrame, schema: Schema
                         ) -> tuple[list[str], list[str]]:
    """
    Binary  := values are a subset of {0, 1}  (enforced, not just nunique<=2).
    Continuous := numeric feature that is not binary.
    """
    binary, continuous = [], []
    for c in schema.feature_cols:
        uniques = set(train[c].dropna().unique().tolist())
        if uniques.issubset({0, 1}):
            binary.append(c)
        else:
            continuous.append(c)
    return binary, continuous


def _build_drop_list(train: pd.DataFrame, test: pd.DataFrame,
                     binary: list[str], continuous: list[str], schema: Schema
                     ) -> tuple[list[str], dict[str, str]]:
    """
    Drop rules (conservative, principled):
      * constant in train  -> no information at all
      * constant in test   -> cannot influence any test prediction
    Sparse-but-nonconstant binaries are KEPT (a tree may use them in interaction).
    """
    drop, reasons = [], {}
    for c in schema.feature_cols:
        if train[c].nunique(dropna=False) <= 1:
            drop.append(c); reasons[c] = "constant in train"
        elif schema.drop_if_constant_in_test and test[c].nunique(dropna=False) <= 1:
            drop.append(c); reasons[c] = "constant in test (cannot affect predictions)"
    return drop, reasons


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def load_data(train_path: str, test_path: str, schema: Schema = SCHEMA,
              verbose: bool = True) -> DataBundle:
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    # ---- 1. Schema / shape assertions ------------------------------------ #
    expected_train_cols = [schema.id_col] + schema.feature_cols + [schema.target_col]
    expected_test_cols = [schema.id_col] + schema.feature_cols
    assert list(train.columns) == expected_train_cols, \
        f"Train columns mismatch.\n got: {list(train.columns)}\n exp: {expected_train_cols}"
    assert list(test.columns) == expected_test_cols, \
        f"Test columns mismatch.\n got: {list(test.columns)}\n exp: {expected_test_cols}"
    assert len(train) == schema.expected_rows, f"Train rows={len(train)} != {schema.expected_rows}"
    assert len(test) == schema.expected_rows, f"Test rows={len(test)} != {schema.expected_rows}"

    # ---- 2. Missing values ----------------------------------------------- #
    assert train.isna().sum().sum() == 0, "Train contains missing values"
    assert test.isna().sum().sum() == 0, "Test contains missing values"

    # ---- 3. Target validity ---------------------------------------------- #
    bad = set(train[schema.target_col].unique()) - set(schema.valid_labels)
    assert not bad, f"Unexpected target labels: {bad}"

    # ---- 4. ID integrity (uniqueness + train/test disjointness) ---------- #
    assert train[schema.id_col].is_unique, "Train IDs not unique"
    assert test[schema.id_col].is_unique, "Test IDs not unique"
    overlap = set(train[schema.id_col]) & set(test[schema.id_col])
    assert not overlap, f"Train/Test ID overlap ({len(overlap)}) — leakage risk"

    # ---- 5. Dtype enforcement -------------------------------------------- #
    binary, continuous = _infer_feature_types(train, schema)
    for c in binary:
        # enforce {0,1} in BOTH splits, then cast to a compact int type
        for name, df in (("train", train), ("test", test)):
            vals = set(df[c].dropna().unique().tolist())
            assert vals.issubset({0, 1}), f"Binary feature {c} has non-{{0,1}} values in {name}: {vals}"
        train[c] = train[c].astype("int8")
        test[c] = test[c].astype("int8")
    for c in continuous:
        train[c] = train[c].astype("float64")
        test[c] = test[c].astype("float64")

    # ---- 6. Structural leakage check: exact train feature-rows in test --- #
    exact = train[schema.feature_cols].merge(
        test[schema.feature_cols].drop_duplicates(),
        on=schema.feature_cols, how="inner")
    assert len(exact) == 0, f"{len(exact)} train feature-rows appear verbatim in test (leakage)"

    # ---- 7. Duplicate rows in train: must be label-consistent ------------ #
    n_dup = int(train.duplicated(subset=schema.feature_cols).sum())
    if n_dup:
        grp = train.groupby(schema.feature_cols, observed=True)[schema.target_col].nunique()
        n_conflict = int((grp > 1).sum())
        assert n_conflict == 0, f"{n_conflict} duplicate feature-groups carry conflicting labels"

    # ---- 8. Feature-type map + drop list --------------------------------- #
    drop_list, drop_reasons = _build_drop_list(train, test, binary, continuous, schema)

    # ---- 9. Data hash for traceability ----------------------------------- #
    data_hash = _hash_frames(train, test)

    bundle = DataBundle(
        X_train=train[schema.feature_cols].copy(),
        y_train=train[schema.target_col].copy(),
        X_test=test[schema.feature_cols].copy(),
        ids_test=test[schema.id_col].copy(),
        binary_feats=binary,
        continuous_feats=continuous,
        drop_list=drop_list,
        drop_reasons=drop_reasons,
        data_hash=data_hash,
        n_duplicate_rows=n_dup,
    )

    if verbose:
        print("Stage 1 — data contract PASSED")
        print(f"  data_hash            : {data_hash}")
        print(f"  train / test rows    : {len(train)} / {len(test)}")
        print(f"  continuous ({len(continuous)})      : {continuous}")
        print(f"  binary     ({len(binary)})     : {binary}")
        print(f"  drop_list            : {drop_list}  {drop_reasons}")
        print(f"  model features       : {len(bundle.model_feats)}")
        print(f"  dup feature-rows     : {n_dup} (label-consistent)")
    return bundle


if __name__ == "__main__":
    from config import TRAIN_PATH, TEST_PATH, set_global_seed
    set_global_seed()
    load_data(TRAIN_PATH, TEST_PATH)
