"""Data contract, 13.98M RCT integrity, covariate balance, and Evidently drift tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pandera.errors
import pytest

from src.data.validate import BINARY_COLS, FEATURE_COLS, validate_dataframe_contract
from src.utils.config import load_json_file, load_metrics_summary


def test_pandera_contract_accepts_valid_sample() -> None:
    """Valid Criteo rows must pass the strict Pandera contract."""
    df = pd.DataFrame(
        {
            "row_id": [1, 2],
            "split_id": [0, 2],
            **{c: [1.0, 2.5] for c in FEATURE_COLS},
            "treatment": [1, 0],
            "conversion": [0, 0],
            "visit": [1, 0],
            "exposure": [1, 0],
        }
    )
    out = validate_dataframe_contract(df)
    assert len(out) == 2


def test_pandera_contract_rejects_non_binary_and_nulls() -> None:
    """Invalid treatment values or NaN covariates must fail Pandera validation."""
    df = pd.DataFrame(
        {
            "row_id": [1],
            "split_id": [0],
            **{c: [np.nan if c == "f0" else 1.0] for c in FEATURE_COLS},
            "treatment": [2],
            "conversion": [0],
            "visit": [0],
            "exposure": [0],
        }
    )
    with pytest.raises((pandera.errors.SchemaErrors, pandera.errors.SchemaError)):
        validate_dataframe_contract(df)


def test_full_13_98m_rct_audit_and_wald_late_identity() -> None:
    """Verify full 13.98M audit metrics and exact Wald LATE = ITT / compliance identity."""
    audit = load_json_file("reports/data_quality_audit.json")
    assert audit["total_rows"] == 13_979_592
    assert audit["null_values_total"] == 0
    assert audit["srm_passed"] is True
    assert audit["one_sided_noncompliance"]["control_exposed_violations"] == 0

    eff = audit["causal_population_effects"]
    comp = audit["one_sided_noncompliance"]["compliance_rate_pct"] / 100.0
    expected_late_pct = (eff["conv_itt_ate_pct"] / 100.0) / comp * 100.0
    assert abs(eff["conv_wald_late_pct"] - expected_late_pct) < 0.05
    assert set(BINARY_COLS) == {"treatment", "conversion", "visit", "exposure"}


def test_all_12_covariates_pass_smd_balance() -> None:
    """All 12 covariates across 13.98M rows must have |SMD| < 0.05."""
    audit = load_json_file("reports/data_quality_audit.json")
    bal = audit["covariate_balance"]
    assert bal["all_balanced"] is True
    assert bal["max_abs_smd"] < 0.05
    assert len(bal["features"]) == 12
    assert all(f["abs_smd"] < 0.05 for f in bal["features"])


def test_evidently_split_stability_vs_rtb_selection_bias() -> None:
    """Train vs Holdout must have low split drift while RTB exposure exhibits strong selection drift."""
    metrics = load_metrics_summary()
    gov = metrics["governance"]
    assert gov["rct_integrity"]["propensity_auc_rct"] < 0.55
    assert gov["evidently_split_stability"]["drifted_columns_count"] == 0
    assert gov["evidently_rtb_selection_bias"]["drifted_columns_count"] >= 10


def test_evidently_balanced_100k_sample_sizes() -> None:
    """Both Split Stability and RTB Selection Bias audits must compare equal 100k vs 100k samples."""
    gov = load_metrics_summary()["governance"]
    for key in ("evidently_split_stability", "evidently_rtb_selection_bias"):
        assert gov[key]["reference_rows"] == 100_000
        assert gov[key]["current_rows"] == 100_000
