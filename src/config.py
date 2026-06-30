"""
Stage 0 — Central configuration.

Single source of truth for paths, the global seed, and the data schema/contract.
No magic numbers or hardcoded paths anywhere else in the project.
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass

import numpy as np

# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
SEED: int = 42


def set_global_seed(seed: int = SEED) -> None:
    """Thread one seed through every stochastic library we use."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


# --------------------------------------------------------------------------- #
# Paths  (repo-relative by default; override via environment for portability)
# --------------------------------------------------------------------------- #
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR: str = os.environ.get("DATA_DIR", os.path.join(_PROJECT_ROOT, "data"))
ARTIFACTS_DIR: str = os.environ.get("ARTIFACTS_DIR", os.path.join(_PROJECT_ROOT, "artifacts"))

TRAIN_FILE: str = os.environ.get("TRAIN_FILE", "train.csv")
TEST_FILE: str = os.environ.get("TEST_FILE", "test.csv")
# Sample submission is optional — handled gracefully if absent.
SUBMISSION_FILE: str = os.environ.get("SUBMISSION_FILE", "sample_submission.csv")

TRAIN_PATH = os.path.join(DATA_DIR, TRAIN_FILE)
TEST_PATH = os.path.join(DATA_DIR, TEST_FILE)
SUBMISSION_PATH = os.path.join(DATA_DIR, SUBMISSION_FILE)


# --------------------------------------------------------------------------- #
# Data contract (the schema we assert against in Stage 1)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Schema:
    id_col: str = "ID"
    target_col: str = "target"
    n_features: int = 21
    feature_prefix: str = "f"
    expected_rows: int = 3200
    valid_labels: tuple = ("class1", "class2", "class3")

    # Feature-type detection / drop rules
    binary_max_unique: int = 2            # a feature is binary iff its values are a subset of {0,1}
    drop_if_constant_in_test: bool = True  # a feature constant in test cannot help any test prediction
    nzv_prevalence: float = 0.01           # binary near-zero-variance threshold (informational flag)

    @property
    def feature_cols(self) -> list[str]:
        return [f"{self.feature_prefix}{i}" for i in range(1, self.n_features + 1)]


SCHEMA = Schema()


# --------------------------------------------------------------------------- #
# Stage 3 — cross-validation settings
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CVConfig:
    n_splits: int = 5      # ~18 class1 rows per validation fold
    n_repeats: int = 3     # 15 fold-scores for a stable mean +/- std (raise to 5 for final comparison)
    seed: int = SEED

    @property
    def n_folds(self) -> int:
        return self.n_splits * self.n_repeats


CV = CVConfig()
