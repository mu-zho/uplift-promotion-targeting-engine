"""Train 6-model LightGBM Causal Suite (incl. R-Learner), calibrate CATE, TreeSHAP & Policy Tree."""

from __future__ import annotations

import gc
import time
from typing import Any

import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
import polars as pl
import shap
from sklearn.metrics import r2_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeRegressor, export_text

from src.features.build_dataset import FEATURE_COLS, assert_clean_feature_matrix
from src.models.policy_optimizer import (
    build_exact_holdout_bins,
    build_propensity_frontier_bins,
    classify_persuasion_quadrants,
    compute_binary_ece,
    compute_decile_calibration,
    compute_expected_promo_profit,
    compute_ipw_qini_curve,
    evaluate_policy_ipw,
    evaluate_policy_on_bins,
    optimize_budget_constrained_policy,
    run_confounding_stress_test,
)
from src.utils.config import load_config, resolve_path, update_metrics_summary


def _predict_binary_proba(model: lgb.LGBMClassifier, x: np.ndarray, chunk_size: int = 500_000) -> np.ndarray:
    """Predict positive-class probabilities in memory-safe chunks."""
    n = len(x)
    out = np.empty(n, dtype=np.float64)
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        out[start:end] = model.predict_proba(x[start:end])[:, 1]
    return out


def _predict_reg(model: lgb.LGBMRegressor, x: np.ndarray, chunk_size: int = 500_000) -> np.ndarray:
    """Predict continuous CATE values in memory-safe chunks."""
    n = len(x)
    out = np.empty(n, dtype=np.float64)
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        out[start:end] = model.predict(x[start:end])
    return out


def _predict_s_learner_arms(
    model: lgb.LGBMClassifier,
    x: np.ndarray,
    chunk_size: int = 400_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (mu0_s, mu1_s) from S-Learner across counterfactual treatment arms."""
    n = len(x)
    mu0 = np.empty(n, dtype=np.float64)
    mu1 = np.empty(n, dtype=np.float64)
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        xb = x[start:end]
        x1 = np.column_stack([xb, np.ones(len(xb), dtype=np.float32)])
        x0 = np.column_stack([xb, np.zeros(len(xb), dtype=np.float32)])
        mu1[start:end] = model.predict_proba(x1)[:, 1]
        mu0[start:end] = model.predict_proba(x0)[:, 1]
    return mu0, mu1


def _extract_policy_tree_rules(
    tree: DecisionTreeRegressor,
    feature_names: list[str],
    x_hold: np.ndarray,
    y_hold: np.ndarray,
    t_hold: np.ndarray,
    e_hold: float,
    margin_v: float,
    discount_d: float,
    ad_cost_c: float,
) -> tuple[pd.DataFrame, dict[int, str]]:
    """Extract interpretable leaf rules and Holdout realized IPW profit per leaf."""
    tree_struct = tree.tree_
    leaf_ids_hold = tree.apply(x_hold)
    total_hold = len(x_hold)
    leaf_rules: dict[int, str] = {}

    def _recurse(node_id: int, conditions: list[str]) -> None:
        left = int(tree_struct.children_left[node_id])
        right = int(tree_struct.children_right[node_id])
        if left == -1 and right == -1:
            leaf_rules[node_id] = " AND ".join(conditions) if conditions else "ALL USERS"
            return
        feat = feature_names[int(tree_struct.feature[node_id])]
        thresh = float(tree_struct.threshold[node_id])
        _recurse(left, [*conditions, f"{feat} <= {thresh:.3f}"])
        _recurse(right, [*conditions, f"{feat} > {thresh:.3f}"])

    _recurse(0, [])

    rows: list[dict[str, Any]] = []
    for leaf_id, rule_str in sorted(leaf_rules.items()):
        mask = leaf_ids_hold == leaf_id
        n_leaf = int(np.sum(mask))
        pred_profit = float(tree_struct.value[leaf_id, 0, 0])
        action = "TARGET" if pred_profit > 0.0 else "SUPPRESS"
        if n_leaf > 0:
            eval_res = evaluate_policy_ipw(
                y_hold, t_hold, mask, margin_v, discount_d, ad_cost_c, propensity=e_hold, n_bootstrap=0
            )
            realized_profit = eval_res["realized_net_profit_usd"]
            realized_inc_conv = eval_res["realized_inc_conversions"]
        else:
            realized_profit = 0.0
            realized_inc_conv = 0.0

        rows.append(
            {
                "leaf_id": int(leaf_id),
                "action": action,
                "rule": rule_str,
                "holdout_users": n_leaf,
                "audience_share_pct": round(n_leaf / max(1, total_hold) * 100.0, 2),
                "avg_predicted_profit_usd": round(pred_profit, 4),
                "holdout_ipw_profit_usd": round(realized_profit, 2),
                "holdout_ipw_inc_conversions": round(realized_inc_conv, 2),
            }
        )

    df_rules = pd.DataFrame(rows).sort_values("avg_predicted_profit_usd", ascending=False).reset_index(drop=True)
    return df_rules, leaf_rules


def _unpack_binary_shap(sv: Any) -> np.ndarray:
    """Normalize TreeExplainer output for binary LightGBM across SHAP versions."""
    if isinstance(sv, list):
        return np.asarray(sv[1], dtype=np.float64)
    arr = np.asarray(sv, dtype=np.float64)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


def _compute_cate_shap(
    winner_name: str,
    winner_models: dict[str, Any],
    x_sample: np.ndarray,
    e_train: float,
) -> pd.DataFrame:
    """Compute true causal CATE TreeSHAP attributions for the winning estimator."""
    if winner_name == "r_learner":
        explainer = shap.TreeExplainer(winner_models["tau_r"])
        shap_vals = np.asarray(explainer.shap_values(x_sample), dtype=np.float64)
    elif winner_name == "dr_learner":
        explainer = shap.TreeExplainer(winner_models["tau_dr"])
        shap_vals = np.asarray(explainer.shap_values(x_sample), dtype=np.float64)
    elif winner_name == "x_learner":
        exp1 = shap.TreeExplainer(winner_models["tau1"])
        exp0 = shap.TreeExplainer(winner_models["tau0"])
        sv1 = np.asarray(exp1.shap_values(x_sample), dtype=np.float64)
        sv0 = np.asarray(exp0.shap_values(x_sample), dtype=np.float64)
        shap_vals = e_train * sv0 + (1.0 - e_train) * sv1
    elif winner_name == "t_learner":
        exp1 = shap.TreeExplainer(winner_models["mu1"])
        exp0 = shap.TreeExplainer(winner_models["mu0"])
        sv1 = _unpack_binary_shap(exp1.shap_values(x_sample))
        sv0 = _unpack_binary_shap(exp0.shap_values(x_sample))
        shap_vals = sv1 - sv0
    else:
        # True S-Learner CATE SHAP: phi_j(X, T=1) - phi_j(X, T=0) isolating treatment heterogeneity
        exp = shap.TreeExplainer(winner_models["s_model"])
        xs1 = np.column_stack([x_sample, np.ones(len(x_sample), dtype=np.float32)])
        xs0 = np.column_stack([x_sample, np.zeros(len(x_sample), dtype=np.float32)])
        sv1 = _unpack_binary_shap(exp.shap_values(xs1))
        sv0 = _unpack_binary_shap(exp.shap_values(xs0))
        shap_vals = sv1[:, :-1] - sv0[:, :-1]

    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    mean_signed = np.mean(shap_vals, axis=0)
    total_abs = float(np.sum(mean_abs)) or 1.0
    return (
        pd.DataFrame(
            {
                "feature": FEATURE_COLS,
                "mean_abs_shap": np.round(mean_abs, 6),
                "share_pct": np.round(mean_abs / total_abs * 100.0, 2),
                "mean_signed_shap": np.round(mean_signed, 6),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )


def train_and_evaluate(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Train 6-model causal suite, calibrate on Val, evaluate Holdout, and export bundle."""
    t0_wall = time.time()
    cfg = cfg or load_config()
    data_cfg = cfg["data"]
    mod_cfg = cfg["modeling"]
    econ_cfg = cfg["unit_economics"]
    app_data_dir = resolve_path(cfg["paths"]["app_data_dir"])
    app_data_dir.mkdir(parents=True, exist_ok=True)

    assert_clean_feature_matrix(cfg["project"]["feature_cols"])

    mlflow.set_tracking_uri(cfg["paths"]["mlflow_tracking_uri"])
    mlflow.set_experiment(cfg["paths"]["mlflow_experiment"])

    print("[train] Loading train_3m & val_1m ...")
    train_pl = pl.read_parquet(resolve_path(data_cfg["train_parquet_path"]))
    val_pl = pl.read_parquet(resolve_path(data_cfg["val_parquet_path"]))

    x_train = train_pl.select(FEATURE_COLS).to_numpy().astype(np.float32, copy=False)
    y_train = train_pl["conversion"].to_numpy().astype(np.float32, copy=False)
    v_train = train_pl["visit"].to_numpy().astype(np.float32, copy=False)
    t_train = train_pl["treatment"].to_numpy().astype(np.int8, copy=False)
    del train_pl
    gc.collect()

    x_val = val_pl.select(FEATURE_COLS).to_numpy().astype(np.float32, copy=False)
    y_val = val_pl["conversion"].to_numpy().astype(np.float32, copy=False)
    v_val = val_pl["visit"].to_numpy().astype(np.float32, copy=False)
    t_val = val_pl["treatment"].to_numpy().astype(np.int8, copy=False)
    del val_pl
    gc.collect()

    e_train = float(np.mean(t_train))
    e_val = float(np.mean(t_val))

    outcome_params = dict(mod_cfg["lgbm_outcome_params"])
    cate_params = dict(mod_cfg["lgbm_cate_params"])
    r_params = dict(mod_cfg["r_learner_params"])
    early_cb = [lgb.early_stopping(stopping_rounds=30, verbose=False)]

    # 1. Propensity Baseline P(conversion=1 | X)
    print("[train] Fitting 1/6 Propensity Baseline ...")
    prop_model = lgb.LGBMClassifier(**outcome_params)
    prop_model.fit(
        x_train,
        y_train.astype(np.int8),
        eval_set=[(x_val, y_val.astype(np.int8))],
        callbacks=early_cb,
    )
    val_scores: dict[str, np.ndarray] = {}
    prop_val = _predict_binary_proba(prop_model, x_val)
    val_scores["Propensity Baseline"] = prop_val

    # 2. S-Learner
    print("[train] Fitting 2/6 S-Learner ...")
    xs_train = np.column_stack([x_train, t_train.astype(np.float32)])
    xs_val = np.column_stack([x_val, t_val.astype(np.float32)])
    s_model = lgb.LGBMClassifier(**outcome_params)
    s_model.fit(
        xs_train,
        y_train.astype(np.int8),
        eval_set=[(xs_val, y_val.astype(np.int8))],
        callbacks=early_cb,
    )
    del xs_train, xs_val
    gc.collect()
    s_mu0_val, s_mu1_val = _predict_s_learner_arms(s_model, x_val)
    val_scores["S-Learner"] = s_mu1_val - s_mu0_val

    # 3. T-Learner (mu1, mu0)
    print("[train] Fitting 3/6 T-Learner (mu1, mu0) ...")
    tr1 = t_train == 1
    tr0 = t_train == 0
    va1 = t_val == 1
    va0 = t_val == 0

    mu1_model = lgb.LGBMClassifier(**outcome_params)
    mu1_model.fit(
        x_train[tr1],
        y_train[tr1].astype(np.int8),
        eval_set=[(x_val[va1], y_val[va1].astype(np.int8))],
        callbacks=early_cb,
    )
    mu0_model = lgb.LGBMClassifier(**outcome_params)
    mu0_model.fit(
        x_train[tr0],
        y_train[tr0].astype(np.int8),
        eval_set=[(x_val[va0], y_val[va0].astype(np.int8))],
        callbacks=early_cb,
    )
    mu1_val = _predict_binary_proba(mu1_model, x_val)
    mu0_val = _predict_binary_proba(mu0_model, x_val)
    val_scores["T-Learner"] = mu1_val - mu0_val

    # 4. X-Learner
    print("[train] Fitting 4/6 X-Learner ...")
    mu0_on_tr1 = _predict_binary_proba(mu0_model, x_train[tr1])
    mu1_on_tr0 = _predict_binary_proba(mu1_model, x_train[tr0])
    d1_train = (y_train[tr1] - mu0_on_tr1).astype(np.float32)
    d0_train = (mu1_on_tr0 - y_train[tr0]).astype(np.float32)
    d1_val = (y_val[va1] - mu0_val[va1]).astype(np.float32)
    d0_val = (mu1_val[va0] - y_val[va0]).astype(np.float32)

    tau1_reg = lgb.LGBMRegressor(**cate_params)
    tau1_reg.fit(x_train[tr1], d1_train, eval_set=[(x_val[va1], d1_val)], callbacks=early_cb)
    tau0_reg = lgb.LGBMRegressor(**cate_params)
    tau0_reg.fit(x_train[tr0], d0_train, eval_set=[(x_val[va0], d0_val)], callbacks=early_cb)
    val_scores["X-Learner"] = e_train * _predict_reg(tau0_reg, x_val) + (1.0 - e_train) * _predict_reg(
        tau1_reg, x_val
    )
    del mu0_on_tr1, mu1_on_tr0, d1_train, d0_train, d1_val, d0_val
    gc.collect()

    # 5. Cross-Fitted 2-Fold DR-Learner
    print("[train] Fitting 5/6 Cross-Fitted DR-Learner ...")
    strata_train = t_train * 2 + y_train.astype(np.int8)
    skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=int(cfg["project"]["seed"]))
    mu1_oof = np.empty(len(x_train), dtype=np.float64)
    mu0_oof = np.empty(len(x_train), dtype=np.float64)
    m_marg_oof = np.empty(len(x_train), dtype=np.float64)

    oof_params = dict(outcome_params)
    oof_params["n_estimators"] = 220
    for fold_idx, (fit_idx, oof_idx) in enumerate(skf.split(x_train, strata_train), start=1):
        print(f"[train]   Cross-fitting fold {fold_idx}/2 ...")
        f_t1 = t_train[fit_idx] == 1
        f_t0 = t_train[fit_idx] == 0
        m1_f = lgb.LGBMClassifier(**oof_params)
        m1_f.fit(x_train[fit_idx][f_t1], y_train[fit_idx][f_t1].astype(np.int8))
        m0_f = lgb.LGBMClassifier(**oof_params)
        m0_f.fit(x_train[fit_idx][f_t0], y_train[fit_idx][f_t0].astype(np.int8))
        mm_f = lgb.LGBMClassifier(**oof_params)
        mm_f.fit(x_train[fit_idx], y_train[fit_idx].astype(np.int8))
        mu1_oof[oof_idx] = _predict_binary_proba(m1_f, x_train[oof_idx])
        mu0_oof[oof_idx] = _predict_binary_proba(m0_f, x_train[oof_idx])
        m_marg_oof[oof_idx] = _predict_binary_proba(mm_f, x_train[oof_idx])
        del m1_f, m0_f, mm_f
        gc.collect()

    phi_train = (
        (mu1_oof - mu0_oof)
        + t_train * (y_train - mu1_oof) / e_train
        - (1.0 - t_train) * (y_train - mu0_oof) / (1.0 - e_train)
    ).astype(np.float32)
    phi_val = (
        (mu1_val - mu0_val)
        + t_val * (y_val - mu1_val) / e_val
        - (1.0 - t_val) * (y_val - mu0_val) / (1.0 - e_val)
    ).astype(np.float32)

    dr_params = dict(cate_params)
    dr_params["min_child_samples"] = 1500
    dr_params["reg_lambda"] = 20.0
    tau_dr_reg = lgb.LGBMRegressor(**dr_params)
    tau_dr_reg.fit(x_train, phi_train, eval_set=[(x_val, phi_val)], callbacks=early_cb)
    val_scores["DR-Learner"] = _predict_reg(tau_dr_reg, x_val)
    del mu1_oof, mu0_oof, phi_train, phi_val
    gc.collect()

    # 6. Cross-Fitted Robinson Orthogonal R-Learner (Nie & Wager 2021)
    print("[train] Fitting 6/6 Orthogonal R-Learner ...")
    res_t_tr = t_train.astype(np.float64) - e_train
    z_r_tr = ((y_train.astype(np.float64) - m_marg_oof) / res_t_tr).astype(np.float32)
    w_r_tr = (res_t_tr ** 2).astype(np.float32)

    res_t_va = t_val.astype(np.float64) - e_val
    z_r_va = ((y_val.astype(np.float64) - prop_val) / res_t_va).astype(np.float32)
    w_r_va = (res_t_va ** 2).astype(np.float32)

    tau_r_reg = lgb.LGBMRegressor(**r_params)
    tau_r_reg.fit(
        x_train,
        z_r_tr,
        sample_weight=w_r_tr,
        eval_set=[(x_val, z_r_va)],
        eval_sample_weight=[w_r_va],
        callbacks=early_cb,
    )
    val_scores["R-Learner"] = _predict_reg(tau_r_reg, x_val)
    del m_marg_oof, res_t_tr, z_r_tr, w_r_tr, res_t_va, z_r_va, w_r_va
    gc.collect()

    # Model selection strictly on calibrated Validation Net Profit gated by Validation Qini >= Propensity
    base_econ = econ_cfg["base_case"]
    mv = float(base_econ["margin_v"])
    dd = float(base_econ["discount_d"])
    cc = float(base_econ["ad_cost_c"])
    ate_val_ipw = float(np.mean(y_val[va1]) - np.mean(y_val[va0]))

    val_benchmark: dict[str, dict[str, Any]] = {}
    candidate_keys = ["S-Learner", "T-Learner", "X-Learner", "DR-Learner", "R-Learner"]
    for name, sc in val_scores.items():
        q_res = compute_ipw_qini_curve(y_val, t_val, sc, propensity=e_val, n_bins=100)
        if name == "Propensity Baseline":
            sel_val_m = sc >= float(np.quantile(sc, 0.80))
            prof_raw_m = evaluate_policy_ipw(y_val, t_val, sel_val_m, mv, dd, cc, propensity=e_val, n_bootstrap=0)
            best_eval_m = prof_raw_m
            raw_profit_usd = float(prof_raw_m["realized_net_profit_usd"])
            adopted_scale_m = 1.0
        else:
            mu0_val_m = s_mu0_val if name == "S-Learner" else mu0_val
            sel_raw_m = optimize_budget_constrained_policy(sc, np.clip(mu0_val_m + sc, 0.0, 1.0), mv, dd, cc)
            prof_raw_m = evaluate_policy_ipw(y_val, t_val, sel_raw_m, mv, dd, cc, propensity=e_val, n_bootstrap=0)
            raw_profit_usd = float(prof_raw_m["realized_net_profit_usd"])

            cand_scale_m = float(np.clip(ate_val_ipw / max(float(np.mean(sc)), 1e-6), 0.75, 1.50))
            sc_scaled_m = sc * cand_scale_m
            sel_scaled_m = optimize_budget_constrained_policy(
                sc_scaled_m, np.clip(mu0_val_m + sc_scaled_m, 0.0, 1.0), mv, dd, cc
            )
            prof_scaled_m = evaluate_policy_ipw(
                y_val, t_val, sel_scaled_m, mv, dd, cc, propensity=e_val, n_bootstrap=0
            )
            if float(prof_scaled_m["realized_net_profit_usd"]) > raw_profit_usd:
                adopted_scale_m = cand_scale_m
                best_eval_m = prof_scaled_m
            else:
                adopted_scale_m = 1.0
                best_eval_m = prof_raw_m

        val_benchmark[name] = {
            "qini_gain_per_1k": q_res["qini_gain_per_1k"],
            "auuc_per_1k": q_res["auuc_per_1k"],
            "qini_coeff": q_res["qini_coeff"],
            "uplift_at_10pct_bps": q_res["uplift_at_10pct_bps"],
            "uplift_at_20pct_bps": q_res["uplift_at_20pct_bps"],
            "val_raw_profit_usd": round(raw_profit_usd, 2),
            "val_base_profit_usd": best_eval_m["realized_net_profit_usd"],
            "val_base_roi_pct": best_eval_m["incremental_roi_pct"],
            "val_cate_scale": round(adopted_scale_m, 4),
        }
        with mlflow.start_run(run_name=f"val_{name.lower().replace(' ', '_')}"):
            mlflow.log_params({"model": name, "train_rows": len(x_train), "val_rows": len(x_val)})
            mlflow.log_metrics(val_benchmark[name])

    prop_val_qini = val_benchmark["Propensity Baseline"]["qini_gain_per_1k"]
    ranked_candidates = [k for k in candidate_keys if val_benchmark[k]["qini_gain_per_1k"] >= prop_val_qini]
    pool = ranked_candidates if ranked_candidates else candidate_keys
    winner_display = max(pool, key=lambda k: val_benchmark[k]["val_base_profit_usd"])
    winner_code = winner_display.lower().replace("-", "_")
    cate_cal_scale = float(val_benchmark[winner_display]["val_cate_scale"])
    print(
        f"[train] Validation Winner: {winner_display} "
        f"(Val Calibrated Profit=${val_benchmark[winner_display]['val_base_profit_usd']:,.0f}, "
        f"Val Qini={val_benchmark[winner_display]['qini_gain_per_1k']:.4f}/1k, scale={cate_cal_scale:.4f})"
    )

    # Secondary Funnel Diagnostic: Visit T-Learner (4.7% rate)
    print("[train] Fitting secondary Visit funnel diagnostic (T-Learner) ...")
    visit_params = dict(outcome_params)
    visit_params["n_estimators"] = 200
    v_mu1 = lgb.LGBMClassifier(**visit_params)
    v_mu1.fit(
        x_train[tr1],
        v_train[tr1].astype(np.int8),
        eval_set=[(x_val[va1], v_val[va1].astype(np.int8))],
        callbacks=early_cb,
    )
    v_mu0 = lgb.LGBMClassifier(**visit_params)
    v_mu0.fit(
        x_train[tr0],
        v_train[tr0].astype(np.int8),
        eval_set=[(x_val[va0], v_val[va0].astype(np.int8))],
        callbacks=early_cb,
    )

    # Distill interpretable Policy Tree on Train predicting calibrated Base-Case Profit
    print("[train] Fitting Distilled Policy Tree on Train ...")
    if winner_code == "s_learner":
        mu0_train_base, mu1_train_s = _predict_s_learner_arms(s_model, x_train)
        tau_train_raw = mu1_train_s - mu0_train_base
    elif winner_code == "r_learner":
        mu0_train_base = _predict_binary_proba(mu0_model, x_train)
        tau_train_raw = _predict_reg(tau_r_reg, x_train)
    elif winner_code == "dr_learner":
        mu0_train_base = _predict_binary_proba(mu0_model, x_train)
        tau_train_raw = _predict_reg(tau_dr_reg, x_train)
    elif winner_code == "x_learner":
        mu0_train_base = _predict_binary_proba(mu0_model, x_train)
        tau_train_raw = e_train * _predict_reg(tau0_reg, x_train) + (1.0 - e_train) * _predict_reg(tau1_reg, x_train)
    else:
        mu0_train_base = _predict_binary_proba(mu0_model, x_train)
        tau_train_raw = _predict_binary_proba(mu1_model, x_train) - mu0_train_base

    tau_train_cal = tau_train_raw * cate_cal_scale
    mu1_train_consistent = np.clip(mu0_train_base + tau_train_cal, 0.0, 1.0)
    mu0_p75_cutoff = float(np.quantile(mu0_train_base, 0.75))

    train_expected_profit = compute_expected_promo_profit(
        tau_train_cal, mu1_train_consistent, mv, dd, cc
    )
    pt_cfg = mod_cfg["policy_tree"]
    policy_tree = DecisionTreeRegressor(
        max_depth=int(pt_cfg["max_depth"]),
        min_samples_leaf=int(pt_cfg["min_samples_leaf"]),
        random_state=int(pt_cfg["random_state"]),
    )
    policy_tree.fit(x_train, train_expected_profit)
    tree_text = export_text(policy_tree, feature_names=FEATURE_COLS)

    feature_stats = {
        col: {
            "median": float(np.median(x_train[:, i])),
            "p10": float(np.quantile(x_train[:, i], 0.10)),
            "p90": float(np.quantile(x_train[:, i], 0.90)),
            "min": float(np.min(x_train[:, i])),
            "max": float(np.max(x_train[:, i])),
        }
        for i, col in enumerate(FEATURE_COLS)
    }

    del x_train, y_train, v_train, t_train, mu0_train_base, mu1_train_consistent, tau_train_raw, tau_train_cal, train_expected_profit
    del x_val, y_val, v_val, t_val, mu1_val, mu0_val, s_mu0_val, s_mu1_val, prop_val, val_scores
    gc.collect()

    # Load full unseen Holdout (~2.80M rows)
    print("[train] Evaluating all 6 models + Policy Tree on full ~2.80M Holdout ...")
    hold_pl = pl.read_parquet(resolve_path(data_cfg["holdout_parquet_path"]))
    x_hold = hold_pl.select(FEATURE_COLS).to_numpy().astype(np.float32, copy=False)
    y_hold = hold_pl["conversion"].to_numpy().astype(np.float64, copy=False)
    v_hold = hold_pl["visit"].to_numpy().astype(np.float64, copy=False)
    t_hold = hold_pl["treatment"].to_numpy().astype(np.float64, copy=False)
    exp_hold = hold_pl["exposure"].to_numpy().astype(np.float64, copy=False)
    del hold_pl
    gc.collect()

    e_hold = float(np.mean(t_hold))
    mu1_t_hold = _predict_binary_proba(mu1_model, x_hold)
    mu0_t_hold = _predict_binary_proba(mu0_model, x_hold)
    s_mu0_hold, s_mu1_hold = _predict_s_learner_arms(s_model, x_hold)

    hold_scores: dict[str, np.ndarray] = {
        "Propensity Baseline": _predict_binary_proba(prop_model, x_hold),
        "S-Learner": s_mu1_hold - s_mu0_hold,
        "T-Learner": mu1_t_hold - mu0_t_hold,
        "X-Learner": e_train * _predict_reg(tau0_reg, x_hold) + (1.0 - e_train) * _predict_reg(tau1_reg, x_hold),
        "DR-Learner": _predict_reg(tau_dr_reg, x_hold),
        "R-Learner": _predict_reg(tau_r_reg, x_hold),
    }

    tau_win_hold = hold_scores[winner_display] * cate_cal_scale
    mu0_hold = s_mu0_hold if winner_code == "s_learner" else mu0_t_hold
    mu1_hold = np.clip(mu0_hold + tau_win_hold, 0.0, 1.0)
    tau_prop_hold = hold_scores["Propensity Baseline"]
    tau_tree_hold = policy_tree.predict(x_hold)

    # Probability calibration Brier & ECE on Holdout arms
    h1_mask = t_hold == 1
    h0_mask = t_hold == 0
    brier_mu1, ece_mu1 = compute_binary_ece(y_hold[h1_mask], mu1_hold[h1_mask])
    brier_mu0, ece_mu0 = compute_binary_ece(y_hold[h0_mask], mu0_hold[h0_mask])

    # Conversion Qini curves on full Holdout
    qini_rows: list[dict[str, Any]] = []
    holdout_models_summary: dict[str, dict[str, Any]] = {}
    for model_name, sc in hold_scores.items():
        q_res = compute_ipw_qini_curve(y_hold, t_hold, sc, propensity=e_hold, n_bins=100)
        holdout_models_summary[model_name] = {
            "qini_gain_per_1k": q_res["qini_gain_per_1k"],
            "auuc_per_1k": q_res["auuc_per_1k"],
            "qini_coeff": q_res["qini_coeff"],
            "uplift_at_10pct_bps": q_res["uplift_at_10pct_bps"],
            "uplift_at_20pct_bps": q_res["uplift_at_20pct_bps"],
            "uplift_at_30pct_bps": q_res["uplift_at_30pct_bps"],
        }
        c_data = q_res["curve"]
        for frac, m_val, r_val in zip(
            c_data["fraction"], c_data["model_inc_per_1k"], c_data["random_inc_per_1k"], strict=True
        ):
            qini_rows.append(
                {
                    "target": "conversion",
                    "model": model_name,
                    "audience_pct": round(frac * 100.0, 2),
                    "model_inc_per_1k": round(m_val, 5),
                    "random_inc_per_1k": round(r_val, 5),
                }
            )

    # Visit funnel diagnostic on Holdout
    tau_visit_hold = _predict_binary_proba(v_mu1, x_hold) - _predict_binary_proba(v_mu0, x_hold)
    visit_qini_model = compute_ipw_qini_curve(v_hold, t_hold, tau_visit_hold, propensity=e_hold, n_bins=100)
    visit_qini_prop = compute_ipw_qini_curve(v_hold, t_hold, tau_prop_hold, propensity=e_hold, n_bins=100)
    for m_label, q_obj in [("Visit T-Learner", visit_qini_model), ("Propensity Baseline", visit_qini_prop)]:
        c_data = q_obj["curve"]
        for frac, m_val, r_val in zip(
            c_data["fraction"], c_data["model_inc_per_1k"], c_data["random_inc_per_1k"], strict=True
        ):
            qini_rows.append(
                {
                    "target": "visit",
                    "model": m_label,
                    "audience_pct": round(frac * 100.0, 2),
                    "model_inc_per_1k": round(m_val, 5),
                    "random_inc_per_1k": round(r_val, 5),
                }
            )
    pd.DataFrame(qini_rows).to_parquet(app_data_dir / "qini_curves.parquet", index=False)

    # Decile calibration
    decile_df = compute_decile_calibration(
        y_hold,
        t_hold,
        tau_win_hold,
        visit=v_hold,
        exposure=exp_hold,
        propensity=e_hold,
        n_deciles=10,
    )
    decile_df.to_parquet(app_data_dir / "decile_uplift.parquet", index=False)
    calib_r2 = float(r2_score(decile_df["observed_uplift_bps"], decile_df["predicted_cate_bps"]))
    calib_corr = float(np.corrcoef(decile_df["observed_uplift_bps"], decile_df["predicted_cate_bps"])[0, 1])

    # Persuasion Quadrants & Base-Case Decision Optimization
    base_exp_profit = compute_expected_promo_profit(tau_win_hold, mu1_hold, mv, dd, cc)
    quadrants_hold = classify_persuasion_quadrants(
        tau_win_hold, mu0_hold, base_exp_profit, mu0_sure_thing_cutoff=mu0_p75_cutoff
    )

    n_hold = len(y_hold)
    mask_blanket = np.ones(n_hold, dtype=bool)
    prop_cutoff = float(np.quantile(tau_prop_hold, 0.80))
    mask_prop_top20 = tau_prop_hold >= prop_cutoff
    mask_naive_uplift = tau_win_hold > (cc / mv)
    mask_optimizer = optimize_budget_constrained_policy(tau_win_hold, mu1_hold, mv, dd, cc)
    mask_policy_tree = tau_tree_hold > 0.0

    policies_spec = {
        "Blanket Targeting (100%)": mask_blanket,
        "Propensity Top-20%": mask_prop_top20,
        "Naive Uplift-Only (Ignore D)": mask_naive_uplift,
        "Distilled Policy Tree": mask_policy_tree,
        "Cannibalization-Aware Optimizer": mask_optimizer,
    }
    policy_comparison: dict[str, dict[str, Any]] = {}
    for pname, pmask in policies_spec.items():
        policy_comparison[pname] = evaluate_policy_ipw(
            y_hold,
            t_hold,
            pmask,
            mv,
            dd,
            cc,
            propensity=e_hold,
            quadrants=quadrants_hold,
            n_bootstrap=0,
        )

    quadrant_summary: list[dict[str, Any]] = []
    for qname in ["Persuadables", "Sure Things", "Lost Causes", "Sleeping Dogs"]:
        qmask = quadrants_hold == qname
        q_eval = evaluate_policy_ipw(
            y_hold, t_hold, qmask, mv, dd, cc, propensity=e_hold, n_bootstrap=0
        )
        quadrant_summary.append(
            {
                "quadrant": qname,
                "users": int(np.sum(qmask)),
                "audience_share_pct": round(float(np.mean(qmask)) * 100.0, 2),
                "mean_predicted_cate_bps": round(float(np.mean(tau_win_hold[qmask])) * 10000.0, 3) if np.any(qmask) else 0.0,
                "mean_baseline_mu0_pct": round(float(np.mean(mu0_hold[qmask])) * 100.0, 3) if np.any(qmask) else 0.0,
                "if_targeted_ipw_profit_usd": q_eval["realized_net_profit_usd"],
                "if_targeted_spend_usd": q_eval["total_spend_usd"],
                "if_targeted_inc_conv": q_eval["realized_inc_conversions"],
            }
        )

    sensitivity_rows: list[dict[str, Any]] = []
    for sc in econ_cfg["scenarios"]:
        s_mv = float(sc["margin_v"])
        s_dd = float(sc["discount_d"])
        s_cc = float(sc["ad_cost_c"])
        s_opt_mask = optimize_budget_constrained_policy(tau_win_hold, mu1_hold, s_mv, s_dd, s_cc)
        s_opt_eval = evaluate_policy_ipw(
            y_hold, t_hold, s_opt_mask, s_mv, s_dd, s_cc, propensity=e_hold, n_bootstrap=0
        )
        s_prop_eval = evaluate_policy_ipw(
            y_hold, t_hold, mask_prop_top20, s_mv, s_dd, s_cc, propensity=e_hold, n_bootstrap=0
        )
        s_blanket_eval = evaluate_policy_ipw(
            y_hold, t_hold, mask_blanket, s_mv, s_dd, s_cc, propensity=e_hold, n_bootstrap=0
        )
        sensitivity_rows.append(
            {
                "scenario": sc["name"],
                "margin_v_usd": s_mv,
                "discount_d_usd": s_dd,
                "ad_cost_c_usd": s_cc,
                "optimizer_target_share_pct": s_opt_eval["targeted_share_pct"],
                "optimizer_net_profit_usd": s_opt_eval["realized_net_profit_usd"],
                "optimizer_roi_pct": s_opt_eval["incremental_roi_pct"],
                "propensity_top20_profit_usd": s_prop_eval["realized_net_profit_usd"],
                "blanket_profit_usd": s_blanket_eval["realized_net_profit_usd"],
                "profit_lift_vs_propensity_usd": round(
                    s_opt_eval["realized_net_profit_usd"] - s_prop_eval["realized_net_profit_usd"], 2
                ),
            }
        )

    rules_df, leaf_rules_map = _extract_policy_tree_rules(
        policy_tree, FEATURE_COLS, x_hold, y_hold, t_hold, e_hold, mv, dd, cc
    )
    rules_df.to_parquet(app_data_dir / "policy_tree_rules.parquet", index=False)

    # Intact full 2.80M Holdout Stress Test (score perturbations evaluated on unconfounded Holdout)
    print("[train] Running intact 2.80M Holdout score-noise & confounding stress test ...")
    stress_test = run_confounding_stress_test(
        y_hold,
        t_hold,
        tau_win_hold,
        mu1_hold,
        mv,
        dd,
        cc,
        propensity=e_hold,
        n_draws=int(cfg["governance"]["confounding_draws"]),
        seed=int(cfg["project"]["seed"]),
    )

    # Save exact full-Holdout 2D policy grid & 100-bin propensity frontier (replaces noisy 200k sim!)
    print("[train] Building exact full-2.80M Holdout 2D simulator bins ...")
    bins_2d = build_exact_holdout_bins(
        y_hold,
        t_hold,
        tau_win_hold,
        mu1_hold,
        mu0_hold,
        n_tau_bins=60,
        n_mu1_bins=25,
        base_margin_v=mv,
        base_discount_d=dd,
        base_ad_cost_c=cc,
    )
    bins_2d.to_parquet(app_data_dir / "holdout_policy_bins.parquet", index=False)
    prop_bins = build_propensity_frontier_bins(y_hold, t_hold, tau_prop_hold, n_bins=100)
    prop_bins.to_parquet(app_data_dir / "propensity_frontier_bins.parquet", index=False)
    bin_eval_base = evaluate_policy_on_bins(
        bins_2d, mv, dd, cc, propensity_e=e_hold, mu0_sure_thing_cutoff=mu0_p75_cutoff
    )
    exact_base_prof = float(policy_comparison["Cannibalization-Aware Optimizer"]["realized_net_profit_usd"])
    bin_parity_err_pct = abs(bin_eval_base["realized_net_profit_usd"] - exact_base_prof) / max(1.0, abs(exact_base_prof)) * 100.0
    print(
        f"[train] 2D Holdout Bins ({len(bins_2d)} cells): bin_profit=${bin_eval_base['realized_net_profit_usd']:,.2f} "
        f"vs exact=${exact_base_prof:,.2f} (parity err={bin_parity_err_pct:.2f}%)"
    )

    old_sim_path = app_data_dir / "holdout_sim_200k.parquet"
    if old_sim_path.exists():
        old_sim_path.unlink()

    # Save 200 diverse Holdout user profiles across all 4 quadrants
    rng = np.random.default_rng(int(cfg["project"]["seed"]))
    profile_rows: list[dict[str, Any]] = []
    for qname in ["Persuadables", "Sure Things", "Lost Causes", "Sleeping Dogs"]:
        q_indices = np.flatnonzero(quadrants_hold == qname)
        if len(q_indices) == 0:
            continue
        chosen = rng.choice(q_indices, size=min(50, len(q_indices)), replace=False)
        for rank_i, h_idx in enumerate(chosen, start=1):
            row_p = {col: float(x_hold[h_idx, fi]) for fi, col in enumerate(FEATURE_COLS)}
            row_p["profile_id"] = f"{qname.replace(' ', '_').lower()}_{rank_i:02d}"
            row_p["quadrant"] = qname
            row_p["mu0"] = round(float(mu0_hold[h_idx]), 6)
            row_p["mu1"] = round(float(mu1_hold[h_idx]), 6)
            row_p["predicted_cate"] = round(float(tau_win_hold[h_idx]), 6)
            row_p["expected_profit_usd"] = round(float(base_exp_profit[h_idx]), 4)
            profile_rows.append(row_p)
    pd.DataFrame(profile_rows).to_parquet(app_data_dir / "user_profiles_sample.parquet", index=False)

    # True CATE TreeSHAP global importance
    print("[train] Computing true CATE TreeSHAP feature drivers ...")
    shap_n = min(int(mod_cfg["shap_sample_rows"]), n_hold)
    shap_idx = rng.choice(n_hold, size=shap_n, replace=False)
    winner_models: dict[str, Any]
    if winner_code == "r_learner":
        winner_models = {"tau_r": tau_r_reg}
    elif winner_code == "dr_learner":
        winner_models = {"tau_dr": tau_dr_reg}
    elif winner_code == "x_learner":
        winner_models = {"tau1": tau1_reg, "tau0": tau0_reg}
    elif winner_code == "t_learner":
        winner_models = {"mu1": mu1_model, "mu0": mu0_model}
    else:
        winner_models = {"s_model": s_model}

    shap_df = _compute_cate_shap(winner_code, winner_models, x_hold[shap_idx], e_train)
    shap_df.to_parquet(app_data_dir / "global_shap_cate.parquet", index=False)

    bundle_payload = {
        "winner_name": winner_display,
        "winner_code": winner_code,
        "winner_models": winner_models,
        "mu1_model": mu1_model,
        "mu0_model": mu0_model,
        "cate_cal_scale": round(cate_cal_scale, 6),
        "policy_tree": policy_tree,
        "leaf_rules": leaf_rules_map,
        "feature_cols": FEATURE_COLS,
        "propensity_e_train": e_train,
        "propensity_e_holdout": e_hold,
        "mu0_p75_cutoff": mu0_p75_cutoff,
        "base_economics": base_econ,
        "feature_stats": feature_stats,
    }
    bundle_path = resolve_path(cfg["paths"]["bundle_path"])
    joblib.dump(bundle_payload, bundle_path, compress=("xz", 3))
    bundle_mb = bundle_path.stat().st_size / (1024 * 1024)
    print(f"[train] Saved {bundle_path} ({bundle_mb:.2f} MB)")

    with mlflow.start_run(run_name=f"holdout_winner_{winner_code}"):
        mlflow.log_params(
            {
                "winner": winner_display,
                "holdout_rows": n_hold,
                "bundle_mb": round(bundle_mb, 3),
                "cate_cal_scale": round(cate_cal_scale, 4),
            }
        )
        mlflow.log_metrics(
            {
                "holdout_qini_gain_per_1k": holdout_models_summary[winner_display]["qini_gain_per_1k"],
                "holdout_auuc_per_1k": holdout_models_summary[winner_display]["auuc_per_1k"],
                "holdout_opt_profit_usd": policy_comparison["Cannibalization-Aware Optimizer"]["realized_net_profit_usd"],
                "holdout_prop_profit_usd": policy_comparison["Propensity Top-20%"]["realized_net_profit_usd"],
            }
        )

    opt_res = policy_comparison["Cannibalization-Aware Optimizer"]
    prop_res = policy_comparison["Propensity Top-20%"]
    blanket_res = policy_comparison["Blanket Targeting (100%)"]

    modeling_summary = {
        "winner_model": winner_display,
        "winner_code": winner_code,
        "cate_cal_scale": round(cate_cal_scale, 4),
        "train_rows": int(cfg["data"]["train_sample_rows"]),
        "val_rows": int(cfg["data"]["val_sample_rows"]),
        "holdout_rows": int(n_hold),
        "bundle_size_mb": round(bundle_mb, 3),
        "probability_calibration": {
            "mu1_holdout_brier": brier_mu1,
            "mu1_holdout_ece": ece_mu1,
            "mu0_holdout_brier": brier_mu0,
            "mu0_holdout_ece": ece_mu0,
        },
        "validation_benchmark": val_benchmark,
        "holdout_benchmark": holdout_models_summary,
        "visit_funnel_diagnostic": {
            "visit_t_learner_qini_gain_per_1k": visit_qini_model["qini_gain_per_1k"],
            "visit_t_learner_auuc_per_1k": visit_qini_model["auuc_per_1k"],
            "visit_t_learner_uplift_at_20pct_pp": round(visit_qini_model["uplift_at_20pct_bps"] / 100.0, 3),
            "propensity_visit_qini_gain_per_1k": visit_qini_prop["qini_gain_per_1k"],
        },
        "decile_calibration": {
            "r2": round(calib_r2, 4),
            "pearson_r": round(calib_corr, 4),
            "top_decile_observed_uplift_bps": float(decile_df.iloc[0]["observed_uplift_bps"]),
            "bottom_decile_observed_uplift_bps": float(decile_df.iloc[-1]["observed_uplift_bps"]),
        },
        "top_shap_drivers": shap_df.head(5).to_dict(orient="records"),
        "policy_tree_text": tree_text,
        "runtime_seconds": round(time.time() - t0_wall, 2),
    }

    optimization_summary = {
        "base_unit_economics": {
            "margin_v_usd": mv,
            "discount_d_usd": dd,
            "ad_cost_c_usd": cc,
        },
        "holdout_policies": policy_comparison,
        "optimizer_profit_lift_vs_propensity_usd": round(
            opt_res["realized_net_profit_usd"] - prop_res["realized_net_profit_usd"], 2
        ),
        "optimizer_profit_lift_vs_blanket_usd": round(
            opt_res["realized_net_profit_usd"] - blanket_res["realized_net_profit_usd"], 2
        ),
        "sure_things_spend_saved_vs_blanket_usd": round(
            blanket_res["wasted_spend_on_sure_things_usd"] - opt_res["wasted_spend_on_sure_things_usd"], 2
        ),
        "quadrant_breakdown": quadrant_summary,
        "sensitivity_scenarios": sensitivity_rows,
        "confounding_stress_test": stress_test,
        "holdout_bins_count": int(len(bins_2d)),
        "holdout_bins_parity_error_pct": round(float(bin_parity_err_pct), 3),
    }

    update_metrics_summary("modeling", modeling_summary)
    update_metrics_summary("optimization", optimization_summary)
    print(
        f"[train] Complete in {modeling_summary['runtime_seconds']}s | "
        f"Optimizer Profit=${opt_res['realized_net_profit_usd']:,.2f} vs "
        f"Propensity=${prop_res['realized_net_profit_usd']:,.2f} vs "
        f"Blanket=${blanket_res['realized_net_profit_usd']:,.2f}"
    )
    return {"modeling": modeling_summary, "optimization": optimization_summary}


def main() -> None:
    train_and_evaluate()


if __name__ == "__main__":
    main()
