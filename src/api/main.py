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
    evaluate_policy_on_bins,
    evaluate_propensity_on_bins,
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
def _load_bins() -> pd.DataFrame:
    cfg = load_config()
    return pd.read_parquet(resolve_path(cfg["paths"]["app_data_dir"]) / "holdout_policy_bins.parquet")


@lru_cache(maxsize=1)
def _load_prop_bins() -> pd.DataFrame:
    cfg = load_config()
    return pd.read_parquet(resolve_path(cfg["paths"]["app_data_dir"]) / "propensity_frontier_bins.parquet")


def _predict_winner_arms(bundle: dict[str, Any], x: np.ndarray) -> tuple[float, float, float]:
    code = bundle["winner_code"]
    models = bundle["winner_models"]
    cate_scale = float(bundle.get("cate_cal_scale", 1.0))
    if code == "s_learner":
        xs1 = np.column_stack([x, np.ones(len(x), dtype=np.float32)])
        xs0 = np.column_stack([x, np.zeros(len(x), dtype=np.float32)])
        mu0 = float(models["s_model"].predict_proba(xs0)[0, 1])
        mu1_raw = float(models["s_model"].predict_proba(xs1)[0, 1])
        tau = (mu1_raw - mu0) * cate_scale
    else:
        mu0 = float(bundle["mu0_model"].predict_proba(x)[0, 1])
        if code == "r_learner":
            tau = float(models["tau_r"].predict(x)[0]) * cate_scale
        elif code == "dr_learner":
            tau = float(models["tau_dr"].predict(x)[0]) * cate_scale
        elif code == "x_learner":
            e = float(bundle["propensity_e_train"])
            t0 = float(models["tau0"].predict(x)[0])
            t1 = float(models["tau1"].predict(x)[0])
            tau = (e * t0 + (1.0 - e) * t1) * cate_scale
        else:
            tau = float(models["mu1"].predict_proba(x)[0, 1] - models["mu0"].predict_proba(x)[0, 1]) * cate_scale
    mu1 = float(np.clip(mu0 + tau, 0.0, 1.0))
    return mu0, mu1, tau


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

    mu0, mu1, tau = _predict_winner_arms(bundle, x)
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
    """Run exact full-2.80M Holdout IPW campaign simulation on pre-aggregated 2D causal bins."""
    bins_df = _load_bins()
    prop_bins_df = _load_prop_bins()
    bundle = _load_bundle()
    prop_e = float(bundle.get("propensity_e_holdout", 0.85))
    mu0_cutoff = float(bundle["mu0_p75_cutoff"])

    opt_eval = evaluate_policy_on_bins(
        bins_df,
        req.margin_v,
        req.discount_d,
        req.ad_cost_c,
        max_target_share=req.max_target_share,
        budget_cap_usd=req.budget_cap_usd,
        propensity_e=prop_e,
        mu0_sure_thing_cutoff=mu0_cutoff,
    )
    prop_share = 0.20 if req.max_target_share >= 0.20 else req.max_target_share
    prop_eval = evaluate_propensity_on_bins(
        prop_bins_df,
        req.margin_v,
        req.discount_d,
        req.ad_cost_c,
        target_share=prop_share,
        propensity_e=prop_e,
    )
    blanket_eval = {
        "realized_net_profit_usd": opt_eval["blanket_net_profit_usd"],
        "total_spend_usd": opt_eval["blanket_spend_usd"],
        "wasted_spend_on_sure_things_usd": opt_eval["blanket_sure_things_waste_usd"],
    }

    return {
        "unit_economics": req.model_dump(),
        "optimizer": opt_eval,
        "propensity_benchmark": prop_eval,
        "blanket_benchmark": blanket_eval,
        "profit_lift_vs_propensity_usd": round(opt_eval["realized_net_profit_usd"] - prop_eval["realized_net_profit_usd"], 2),
        "profit_lift_vs_blanket_usd": round(opt_eval["realized_net_profit_usd"] - blanket_eval["realized_net_profit_usd"], 2),
    }
