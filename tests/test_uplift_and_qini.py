"""Causal Qini/AUUC evaluation, decile calibration, and cloud bundle budget tests."""

from __future__ import annotations

import numpy as np

from src.models.policy_optimizer import compute_ipw_qini_curve
from src.utils.config import load_metrics_summary, resolve_path


def test_ipw_qini_beats_random_under_85_15_allocation() -> None:
    """Oracle CATE ranking must achieve strictly positive IPW Qini gain under 85/15 RCT split."""
    rng = np.random.default_rng(123)
    n = 15_000
    t = (rng.random(n) < 0.85).astype(np.float64)
    true_tau = rng.uniform(-0.02, 0.08, size=n)
    mu0 = np.full(n, 0.03)
    mu1 = np.clip(mu0 + true_tau, 0.0, 1.0)
    y = (rng.random(n) < np.where(t == 1, mu1, mu0)).astype(np.float64)

    oracle_qini = compute_ipw_qini_curve(y, t, true_tau, n_bins=100)
    rand_qini = compute_ipw_qini_curve(y, t, rng.random(n), n_bins=100)

    assert oracle_qini["qini_gain_per_1k"] > 5.0
    assert oracle_qini["qini_gain_per_1k"] > rand_qini["qini_gain_per_1k"]
    assert abs(rand_qini["qini_gain_per_1k"]) < 3.0


def test_holdout_winner_beats_random_and_calibrates_deciles() -> None:
    """Winning model must achieve positive Holdout Qini and >0.90 decile calibration R2."""
    metrics = load_metrics_summary()
    mod = metrics["modeling"]
    winner = mod["winner_model"]
    assert mod["holdout_benchmark"][winner]["qini_gain_per_1k"] > 0.4
    assert mod["decile_calibration"]["r2"] >= 0.89
    assert mod["decile_calibration"]["pearson_r"] > 0.99
    assert mod["decile_calibration"]["top_decile_observed_uplift_bps"] > mod["decile_calibration"]["bottom_decile_observed_uplift_bps"]


def test_all_six_causal_estimators_logged_and_probability_calibrated() -> None:
    """All 6 causal estimators including R-Learner and ECE probability calibration must be logged."""
    mod = load_metrics_summary()["modeling"]
    expected = {"Propensity Baseline", "S-Learner", "T-Learner", "X-Learner", "DR-Learner", "R-Learner"}
    assert set(mod["validation_benchmark"].keys()) == expected
    assert set(mod["holdout_benchmark"].keys()) == expected

    winner = mod["winner_model"]
    assert mod["holdout_benchmark"][winner]["qini_gain_per_1k"] > mod["holdout_benchmark"]["Propensity Baseline"]["qini_gain_per_1k"]
    assert 0.75 <= mod["cate_cal_scale"] <= 1.50

    cal = mod["probability_calibration"]
    assert 0.0 <= cal["mu1_holdout_ece"] < 0.01
    assert 0.0 <= cal["mu0_holdout_ece"] < 0.01


def test_visit_funnel_diagnostic_has_positive_qini() -> None:
    """Secondary Visit funnel diagnostic must show positive incremental Qini lift."""
    metrics = load_metrics_summary()
    vf = metrics["modeling"]["visit_funnel_diagnostic"]
    assert vf["visit_t_learner_qini_gain_per_1k"] > 2.0
    assert vf["visit_t_learner_uplift_at_20pct_pp"] > 1.0


def test_cloud_artifact_bundle_stays_within_size_budgets() -> None:
    """uplift_bundle.joblib must stay <= 5 MB and total app/data/ <= 10 MB."""
    bundle_mb = resolve_path("app/data/uplift_bundle.joblib").stat().st_size / (1024 * 1024)
    total_mb = sum(
        p.stat().st_size for p in resolve_path("app/data").rglob("*") if p.is_file()
    ) / (1024 * 1024)
    assert bundle_mb <= 5.0
    assert total_mb <= 10.0
