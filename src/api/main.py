"""FastAPI serving layer for single-user causal scoring and campaign optimization."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.features.build_dataset import FEATURE_COLS
from src.models.policy_optimizer import (
    classify_persuasion_quadrants,
    compute_expected_promo_profit,
    evaluate_policy_ipw,
    optimize_budget_constrained_policy,
)
from src.utils.config import load_config, load_metrics_summary, resolve_path

app = FastAPI(
    title="Uplift Promotion Targeting & Causal ROI API",
    version="0.1.0",
    description="Criteo Uplift v2.1 causal inference scoring and cannibalization-aware promotion optimization.",
)


@lru_cache(maxsize=1)
def _load_bundle() -> dict[str, Any]:
    cfg = load_config()
    return joblib.load(resolve_path(cfg["paths"]["bundle_path"]))


@lru_cache(maxsize=1)
def _load_holdout_sim() -> pd.DataFrame:
    cfg = load_config()
    return pd.read_parquet(resolve_path(cfg["paths"]["app_data_dir"]) / "holdout_sim_200k.parquet")


def _predict_winner_cate(bundle: dict[str, Any], x: np.ndarray) -> np.ndarray:
    code = bundle["winner_code"]
    models = bundle["winner_models"]
    if code == "dr_learner":
        return np.asarray(models["tau_dr"].predict(x), dtype=np.float64)
    if code == "x_learner":
        e = float(bundle["propensity_e_train"])
        t0 = np.asarray(models["tau0"].predict(x), dtype=np.float64)
        t1 = np.asarray(models["tau1"].predict(x), dtype=np.float64)
        return e * t0 + (1.0 - e) * t1
    if code == "t_learner":
        return np.asarray(models["mu1"].predict_proba(x)[:, 1] - models["mu0"].predict_proba(x)[:, 1], dtype=np.float64)
    xs1 = np.column_stack([x, np.ones(len(x), dtype=np.float32)])
    xs0 = np.column_stack([x, np.zeros(len(x), dtype=np.float32)])
    return np.asarray(
        models["s_model"].predict_proba(xs1)[:, 1] - models["s_model"].predict_proba(xs0)[:, 1],
        dtype=np.float64,
    )


class UserScoreRequest(BaseModel):
    """Pre-treatment user covariates f0..f11 and optional unit-economic overrides."""

    f0: float = 12.616365
    f1: float = 10.059654
    f2: float = 8.976429
    f3: float = 4.679882
    f4: float = 10.280525
    f5: float = 4.115453
    f6: float = -2.411115
    f7: float = 4.833815
    f8: float = 3.971858
    f9: float = 13.190056
    f10: float = 5.300375
    f11: float = -0.168679
    margin_v: float = Field(default=100.0, gt=0.0)
    discount_d: float = Field(default=25.0, ge=0.0)
    ad_cost_c: float = Field(default=0.05, ge=0.0)


class CampaignOptimizeRequest(BaseModel):
    """Unit economics and budget constraints for Holdout campaign simulation."""

    margin_v: float = Field(default=100.0, gt=0.0)
    discount_d: float = Field(default=25.0, ge=0.0)
    ad_cost_c: float = Field(default=0.05, ge=0.0)
    max_target_share: float = Field(default=1.0, gt=0.0, le=1.0)
    budget_cap_usd: float | None = Field(default=None, ge=0.0)


@app.get("/health")
def health() -> dict[str, Any]:
    """Liveness check verifying bundle and metrics summary availability."""
    metrics = load_metrics_summary()
    return {
        "status": "ok",
        "winner_model": metrics.get("modeling", {}).get("winner_model"),
        "holdout_rows": metrics.get("modeling", {}).get("holdout_rows"),
    }


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    """Return verified model governance, Holdout benchmarks, and unit economics."""
    metrics = load_metrics_summary()
    return {
        "data_quality": metrics.get("data_quality", {}),
        "modeling": metrics.get("modeling", {}),
        "optimization": metrics.get("optimization", {}),
        "governance": metrics.get("governance", {}),
    }


@app.post("/score-user")
def score_user(req: UserScoreRequest) -> dict[str, Any]:
    """Score a single user's CATE, persuasion quadrant, profit, and Policy Tree rule."""
    bundle = _load_bundle()
    x = np.array([[getattr(req, col) for col in FEATURE_COLS]], dtype=np.float32)

    mu1 = float(bundle["mu1_model"].predict_proba(x)[0, 1])
    mu0 = float(bundle["mu0_model"].predict_proba(x)[0, 1])
    tau = float(_predict_winner_cate(bundle, x)[0])
    exp_profit = float(compute_expected_promo_profit(tau, mu1, req.margin_v, req.discount_d, req.ad_cost_c))

    quadrant = str(
        classify_persuasion_quadrants(
            np.array([tau]),
            np.array([mu0]),
            np.array([exp_profit]),
            mu0_sure_thing_cutoff=float(bundle["mu0_p75_cutoff"]),
        )[0]
    )
    leaf_id = int(bundle["policy_tree"].apply(x)[0])
    leaf_rule = bundle["leaf_rules"].get(leaf_id, "ALL USERS")
    action = "TARGET" if exp_profit > 0.0 else "SUPPRESS"

    # Normalized deviation from Train medians for rapid local driver explanation
    f_stats = bundle["feature_stats"]
    deviations = []
    for col in FEATURE_COLS:
        val = float(getattr(req, col))
        spread = max(1e-6, abs(f_stats[col]["p90"] - f_stats[col]["p10"]))
        z = (val - f_stats[col]["median"]) / spread
        deviations.append({"feature": col, "value": round(val, 4), "train_median": round(f_stats[col]["median"], 4), "normalized_shift": round(z, 3)})
    deviations.sort(key=lambda r: abs(r["normalized_shift"]), reverse=True)

    return {
        "winner_model": bundle["winner_name"],
        "mu0_conversion_prob": round(mu0, 6),
        "mu1_conversion_prob": round(mu1, 6),
        "predicted_cate": round(tau, 6),
        "predicted_cate_bps": round(tau * 10000.0, 3),
        "expected_net_profit_usd": round(exp_profit, 4),
        "persuasion_quadrant": quadrant,
        "recommended_action": action,
        "policy_tree_leaf_id": leaf_id,
        "policy_tree_rule": leaf_rule,
        "top_covariate_shifts": deviations[:5],
    }


@app.post("/optimize-campaign")
def optimize_campaign(req: CampaignOptimizeRequest) -> dict[str, Any]:
    """Run IPW campaign profit simulation across Holdout under given unit economics & budget."""
    metrics = load_metrics_summary()
    sim_df = _load_holdout_sim()
    scale_factor = float(metrics.get("optimization", {}).get("holdout_sim_scale_factor", 1.0))

    y = sim_df["conversion"].to_numpy(dtype=np.float64)
    t = sim_df["treatment"].to_numpy(dtype=np.float64)
    mu0 = sim_df["mu0"].to_numpy(dtype=np.float64)
    mu1 = sim_df["mu1"].to_numpy(dtype=np.float64)
    tau = sim_df["tau_win"].to_numpy(dtype=np.float64)
    prop_score = sim_df["tau_prop"].to_numpy(dtype=np.float64)

    bundle = _load_bundle()
    exp_profit = compute_expected_promo_profit(tau, mu1, req.margin_v, req.discount_d, req.ad_cost_c)
    quads = classify_persuasion_quadrants(tau, mu0, exp_profit, mu0_sure_thing_cutoff=float(bundle["mu0_p75_cutoff"]))

    scaled_budget = (req.budget_cap_usd / scale_factor) if req.budget_cap_usd is not None else None
    opt_mask = optimize_budget_constrained_policy(
        tau,
        mu1,
        req.margin_v,
        req.discount_d,
        req.ad_cost_c,
        max_target_share=req.max_target_share,
        budget_cap_usd=scaled_budget,
    )
    opt_eval = evaluate_policy_ipw(
        y,
        t,
        opt_mask,
        req.margin_v,
        req.discount_d,
        req.ad_cost_c,
        quadrants=quads,
        scale_factor=scale_factor,
        n_bootstrap=0,
    )

    prop_cutoff = float(np.quantile(prop_score, max(0.0, 1.0 - req.max_target_share))) if req.max_target_share < 1.0 else float(np.quantile(prop_score, 0.80))
    prop_mask = prop_score >= prop_cutoff
    prop_eval = evaluate_policy_ipw(
        y,
        t,
        prop_mask,
        req.margin_v,
        req.discount_d,
        req.ad_cost_c,
        quadrants=quads,
        scale_factor=scale_factor,
        n_bootstrap=0,
    )
    blanket_eval = evaluate_policy_ipw(
        y,
        t,
        np.ones(len(y), dtype=bool),
        req.margin_v,
        req.discount_d,
        req.ad_cost_c,
        quadrants=quads,
        scale_factor=scale_factor,
        n_bootstrap=0,
    )

    return {
        "unit_economics": req.model_dump(),
        "optimizer": opt_eval,
        "propensity_benchmark": prop_eval,
        "blanket_benchmark": blanket_eval,
        "profit_lift_vs_propensity_usd": round(opt_eval["realized_net_profit_usd"] - prop_eval["realized_net_profit_usd"], 2),
        "profit_lift_vs_blanket_usd": round(opt_eval["realized_net_profit_usd"] - blanket_eval["realized_net_profit_usd"], 2),
    }
