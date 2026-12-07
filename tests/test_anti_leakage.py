"""Structural anti-leakage, split isolation, and perturbation invariance tests."""

from __future__ import annotations

import joblib
import numpy as np
import pytest

from src.features.build_dataset import FEATURE_COLS, FORBIDDEN_FEATURES, assert_clean_feature_matrix
from src.utils.config import load_metrics_summary, resolve_path


def test_assert_clean_feature_matrix_blocks_forbidden_columns() -> None:
    """Passing post-treatment exposure, visit, conversion, or treatment must raise ValueError."""
    for forbidden in ("exposure", "visit", "conversion", "treatment", "row_id", "split_id"):
        with pytest.raises(ValueError, match="Leakage|mismatch"):
            assert_clean_feature_matrix([*FEATURE_COLS[:-1], forbidden])


def test_serialized_bundle_uses_strictly_pre_treatment_features() -> None:
    """Deployed bundle feature list must contain only f0..f11 and exclude forbidden columns."""
    bundle = joblib.load(resolve_path("app/data/uplift_bundle.joblib"))
    assert bundle["feature_cols"] == FEATURE_COLS
    assert not FORBIDDEN_FEATURES.intersection(bundle["feature_cols"])


def test_splits_report_zero_row_id_overlap() -> None:
    """Train, Validation, and Holdout partitions must have zero row_id overlap."""
    metrics = load_metrics_summary()
    splits = metrics["splits"]
    assert splits["zero_row_id_overlap"] is True
    assert splits["train"]["materialized_rows"] == 3_000_000
    assert splits["validation"]["materialized_rows"] == 1_000_000
    assert splits["holdout"]["materialized_rows"] > 2_700_000


def test_post_treatment_perturbation_invariance_on_scoring_inputs() -> None:
    """Modifying post-treatment exposure or visit labels in input records cannot alter predictions."""
    bundle = joblib.load(resolve_path("app/data/uplift_bundle.joblib"))
    rng = np.random.default_rng(7)
    raw_df_a = {col: rng.normal(size=10).astype(np.float32) for col in FEATURE_COLS}
    raw_df_a["exposure"] = np.zeros(10, dtype=np.int8)
    raw_df_a["visit"] = np.zeros(10, dtype=np.int8)

    raw_df_b = {**raw_df_a, "exposure": np.ones(10, dtype=np.int8), "visit": np.ones(10, dtype=np.int8)}

    x_a = np.column_stack([raw_df_a[c] for c in bundle["feature_cols"]])
    x_b = np.column_stack([raw_df_b[c] for c in bundle["feature_cols"]])
    p_a = bundle["mu1_model"].predict_proba(x_a)[:, 1]
    p_b = bundle["mu1_model"].predict_proba(x_b)[:, 1]
    np.testing.assert_array_equal(p_a, p_b)
