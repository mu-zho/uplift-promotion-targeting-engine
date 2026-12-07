"""Unit-economics profit formula, Sure-Things suppression, and budget constraint tests."""

from __future__ import annotations

import numpy as np

from src.models.policy_optimizer import (
    classify_persuasion_quadrants,
    compute_expected_promo_profit,
    evaluate_policy_ipw,
    optimize_budget_constrained_policy,
)
from src.utils.config import load_metrics_summary


def test_expected_promo_profit_closed_form() -> None:
    """Verify V*tau - D*mu1 - c_ad matches exact arithmetic."""
    profit = compute_expected_promo_profit(
        tau=0.02, mu1=0.10, margin_v=100.0, discount_d=25.0, ad_cost_c=0.05
    )
    # 100*0.02 - 25*0.10 - 0.05 = 2.0 - 2.5 - 0.05 = -0.55
    assert abs(float(profit) - (-0.55)) < 1e-9


def test_optimizer_suppresses_sure_things_with_high_mu1() -> None:
    """A high-baseline Sure Thing with positive tau must be suppressed when D*mu1 exceeds V*tau."""
    tau = np.array([0.03, 0.015, -0.01, 0.0001])
    mu0 = np.array([0.01, 0.25, 0.20, 0.001])
    mu1 = mu0 + tau
    # User 0 (Persuadable): 100*0.03 - 25*0.04 - 0.05 = +1.95
    # User 1 (Sure Thing): 100*0.015 - 25*0.265 - 0.05 = -5.175
    sel = optimize_budget_constrained_policy(tau, mu1, margin_v=100.0, discount_d=25.0, ad_cost_c=0.05)
    assert list(sel) == [True, False, False, False]

    exp_p = compute_expected_promo_profit(tau, mu1, 100.0, 25.0, 0.05)
    quads = classify_persuasion_quadrants(tau, mu0, exp_p, mu0_sure_thing_cutoff=0.15)
    assert list(quads) == ["Persuadables", "Sure Things", "Sleeping Dogs", "Lost Causes"]


def test_budget_cap_and_max_reach_constraints_enforced() -> None:
    """Greedy knapsack must respect both max_target_share and budget_cap_usd."""
    tau = np.array([0.05, 0.04, 0.03, 0.02])
    mu1 = np.array([0.06, 0.06, 0.05, 0.05])
    # Each user unit cost is ~0.05 + 25*0.06 = $1.55
    sel_share = optimize_budget_constrained_policy(tau, mu1, 100.0, 25.0, 0.05, max_target_share=0.50)
    assert int(np.sum(sel_share)) == 2

    sel_budget = optimize_budget_constrained_policy(tau, mu1, 100.0, 25.0, 0.05, budget_cap_usd=2.0)
    assert int(np.sum(sel_budget)) == 1


def test_pure_adtech_mode_d_zero_matches_ad_cost_threshold() -> None:
    """When discount_d=0, optimizer targets users whenever V*tau > c_ad."""
    tau = np.array([0.002, 0.0004, -0.001])
    mu1 = np.array([0.50, 0.50, 0.50])
    sel = optimize_budget_constrained_policy(tau, mu1, margin_v=100.0, discount_d=0.0, ad_cost_c=0.05)
    assert list(sel) == [True, False, False]

    res = evaluate_policy_ipw(
        np.array([1, 0, 0]), np.array([1, 1, 0]), sel, margin_v=100.0, discount_d=0.0, ad_cost_c=0.05, propensity=0.5, n_bootstrap=0
    )
    assert res["targeted_users"] == 1
    assert abs(res["total_spend_usd"] - 0.05) < 1e-6


def test_holdout_optimizer_outperforms_blanket_and_propensity() -> None:
    """Verified Holdout Cannibalization-Aware Optimizer must beat Blanket & Propensity Top-20%."""
    opt = load_metrics_summary()["optimization"]
    pols = opt["holdout_policies"]
    c_opt = pols["Cannibalization-Aware Optimizer"]
    prop = pols["Propensity Top-20%"]
    blanket = pols["Blanket Targeting (100%)"]

    assert c_opt["realized_net_profit_usd"] > prop["realized_net_profit_usd"] > blanket["realized_net_profit_usd"]
    assert c_opt["wasted_spend_on_sure_things_usd"] == 0.0
    assert prop["wasted_spend_on_sure_things_usd"] > 100_000.0
