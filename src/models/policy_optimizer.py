"""Decoupled causal uplift evaluation, 4-quadrant segmentation, and promotion profit optimization.

This module intentionally uses only stdlib, NumPy, and pandas so Streamlit Cloud and
lightweight inference services stay free of heavy training/data dependencies.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_binary_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple[float, float]:
    """Compute (Brier score, Expected Calibration Error) for binary probability estimates."""
    y_arr = np.asarray(y_true, dtype=np.float64)
    p_arr = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    brier = float(np.mean((y_arr - p_arr) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(y_arr))
    for i in range(n_bins):
        if i == 0:
            mask = (p_arr >= edges[i]) & (p_arr <= edges[i + 1])
        else:
            mask = (p_arr > edges[i]) & (p_arr <= edges[i + 1])
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y_arr[mask])) - float(np.mean(p_arr[mask])))
    return round(brier, 6), round(ece, 6)


def compute_ipw_qini_curve(
    y: np.ndarray,
    t: np.ndarray,
    score: np.ndarray,
    propensity: float | None = None,
    n_bins: int = 100,
) -> dict[str, Any]:
    """Compute unbiased Horvitz-Thompson IPW Qini curve, AUUC, Qini score, and Uplift@K."""
    y_arr = np.asarray(y, dtype=np.float64)
    t_arr = np.asarray(t, dtype=np.float64)
    s_arr = np.asarray(score, dtype=np.float64)
    n = len(y_arr)
    if n == 0:
        raise ValueError("Cannot compute Qini curve on empty array")

    e = float(np.mean(t_arr)) if propensity is None else float(propensity)
    if not (0.0 < e < 1.0):
        raise ValueError(f"Propensity e must lie in (0, 1), got {e}")

    order = np.argsort(-s_arr, kind="mergesort")
    y_ord = y_arr[order]
    t_ord = t_arr[order]

    # Unbiased per-observation Horvitz-Thompson incremental outcome
    ipw_inc = (y_ord * t_ord) / e - (y_ord * (1.0 - t_ord)) / (1.0 - e)
    cum_inc = np.cumsum(ipw_inc)
    total_inc = float(cum_inc[-1])

    grid_idx = np.linspace(0, n, n_bins + 1, dtype=int)
    fractions = grid_idx / float(n)
    curve_inc = np.zeros(n_bins + 1, dtype=np.float64)
    curve_inc[1:] = cum_inc[grid_idx[1:] - 1]
    random_inc = fractions * total_inc

    _trapz = getattr(np, "trapezoid", None) or np.trapz
    auuc_per_1k = float(_trapz(curve_inc, fractions) / n * 1000.0)
    random_per_1k = float(_trapz(random_inc, fractions) / n * 1000.0)
    qini_gain_per_1k = auuc_per_1k - random_per_1k

    denom = 0.5 * abs(total_inc)
    qini_coeff = float((_trapz(curve_inc - random_inc, fractions)) / denom) if denom > 1e-12 else 0.0

    def _uplift_at_k(pct: float) -> float:
        k = max(1, int(round(n * pct)))
        yk = y_ord[:k]
        tk = t_ord[:k]
        n1 = float(np.sum(tk == 1))
        n0 = float(np.sum(tk == 0))
        if n1 == 0.0 or n0 == 0.0:
            return 0.0
        r1 = float(np.mean(yk[tk == 1]))
        r0 = float(np.mean(yk[tk == 0]))
        return r1 - r0

    return {
        "n_obs": n,
        "propensity_e": e,
        "total_ipw_incremental": total_inc,
        "ate_bps": (total_inc / n) * 10000.0,
        "auuc_per_1k": round(auuc_per_1k, 6),
        "random_auuc_per_1k": round(random_per_1k, 6),
        "qini_gain_per_1k": round(qini_gain_per_1k, 6),
        "qini_coeff": round(qini_coeff, 6),
        "uplift_at_10pct_bps": round(_uplift_at_k(0.10) * 10000.0, 4),
        "uplift_at_20pct_bps": round(_uplift_at_k(0.20) * 10000.0, 4),
        "uplift_at_30pct_bps": round(_uplift_at_k(0.30) * 10000.0, 4),
        "curve": {
            "fraction": fractions.tolist(),
            "model_inc_per_1k": (curve_inc / n * 1000.0).tolist(),
            "random_inc_per_1k": (random_inc / n * 1000.0).tolist(),
        },
    }


def compute_decile_calibration(
    y: np.ndarray,
    t: np.ndarray,
    tau_pred: np.ndarray,
    visit: np.ndarray | None = None,
    exposure: np.ndarray | None = None,
    propensity: float | None = None,
    n_deciles: int = 10,
) -> pd.DataFrame:
    """Compute observed IPW uplift, 95% CI, and funnel rates across predicted CATE deciles."""
    y_arr = np.asarray(y, dtype=np.float64)
    t_arr = np.asarray(t, dtype=np.float64)
    tau_arr = np.asarray(tau_pred, dtype=np.float64)
    e = float(np.mean(t_arr)) if propensity is None else float(propensity)

    order = np.argsort(-tau_arr, kind="mergesort")
    bins = np.array_split(order, n_deciles)

    rows: list[dict[str, Any]] = []
    for idx, b_idx in enumerate(bins, start=1):
        yb = y_arr[b_idx]
        tb = t_arr[b_idx]
        taub = tau_arr[b_idx]
        m1 = tb == 1
        m0 = tb == 0
        r1 = float(np.mean(yb[m1])) if np.any(m1) else 0.0
        r0 = float(np.mean(yb[m0])) if np.any(m0) else 0.0
        obs_uplift = r1 - r0
        n1 = max(1, int(np.sum(m1)))
        n0 = max(1, int(np.sum(m0)))
        se = float(np.sqrt((r1 * (1.0 - r1)) / n1 + (r0 * (1.0 - r0)) / n0))

        ipw_vec = (yb * tb) / e - (yb * (1.0 - tb)) / (1.0 - e)
        row: dict[str, Any] = {
            "decile": idx,
            "decile_label": f"D{idx} ({'Top' if idx == 1 else 'Bottom' if idx == n_deciles else f'{idx*10}%'})",
            "n_users": int(len(b_idx)),
            "predicted_cate_bps": round(float(np.mean(taub)) * 10000.0, 3),
            "observed_uplift_bps": round(obs_uplift * 10000.0, 3),
            "ipw_uplift_bps": round(float(np.mean(ipw_vec)) * 10000.0, 3),
            "uplift_ci95_low_bps": round((obs_uplift - 1.96 * se) * 10000.0, 3),
            "uplift_ci95_high_bps": round((obs_uplift + 1.96 * se) * 10000.0, 3),
            "treated_rate_pct": round(r1 * 100.0, 4),
            "control_rate_pct": round(r0 * 100.0, 4),
        }
        if visit is not None:
            vb = np.asarray(visit, dtype=np.float64)[b_idx]
            vr1 = float(np.mean(vb[m1])) if np.any(m1) else 0.0
            vr0 = float(np.mean(vb[m0])) if np.any(m0) else 0.0
            row["visit_uplift_pp"] = round((vr1 - vr0) * 100.0, 4)
        if exposure is not None:
            eb = np.asarray(exposure, dtype=np.float64)[b_idx]
            row["treated_exposure_pct"] = round(float(np.mean(eb[m1])) * 100.0, 4) if np.any(m1) else 0.0
        rows.append(row)

    return pd.DataFrame(rows)


def compute_expected_promo_profit(
    tau: np.ndarray | float,
    mu1: np.ndarray | float,
    margin_v: float,
    discount_d: float,
    ad_cost_c: float,
) -> np.ndarray | float:
    """Cannibalization-aware incremental profit: V * tau(x) - D * mu1(x) - c_ad."""
    return margin_v * tau - discount_d * mu1 - ad_cost_c


def classify_persuasion_quadrants(
    tau: np.ndarray,
    mu0: np.ndarray,
    expected_profit: np.ndarray,
    mu0_sure_thing_cutoff: float | None = None,
) -> np.ndarray:
    """Assign each user to Persuadables, Sure Things, Lost Causes, or Sleeping Dogs."""
    tau_arr = np.asarray(tau, dtype=np.float64)
    mu0_arr = np.asarray(mu0, dtype=np.float64)
    profit_arr = np.asarray(expected_profit, dtype=np.float64)
    cutoff = (
        float(np.quantile(mu0_arr, 0.75))
        if mu0_sure_thing_cutoff is None
        else float(mu0_sure_thing_cutoff)
    )

    quadrants = np.full(len(tau_arr), "Lost Causes", dtype=object)
    is_sleeping = tau_arr < 0.0
    is_persuadable = (tau_arr > 0.0) & (profit_arr > 0.0)
    is_sure_thing = (tau_arr >= 0.0) & (~is_persuadable) & (mu0_arr >= cutoff)

    quadrants[is_sure_thing] = "Sure Things"
    quadrants[is_persuadable] = "Persuadables"
    quadrants[is_sleeping] = "Sleeping Dogs"
    return quadrants


def optimize_budget_constrained_policy(
    tau: np.ndarray,
    mu1: np.ndarray,
    margin_v: float,
    discount_d: float,
    ad_cost_c: float,
    max_target_share: float = 1.0,
    budget_cap_usd: float | None = None,
) -> np.ndarray:
    """Select users maximizing net incremental profit subject to share and budget constraints."""
    tau_arr = np.asarray(tau, dtype=np.float64)
    mu1_arr = np.asarray(mu1, dtype=np.float64)
    n = len(tau_arr)
    selected = np.zeros(n, dtype=bool)
    if n == 0 or max_target_share <= 0.0:
        return selected

    expected_profit = compute_expected_promo_profit(tau_arr, mu1_arr, margin_v, discount_d, ad_cost_c)
    expected_unit_cost = np.maximum(ad_cost_c + discount_d * np.clip(mu1_arr, 0.0, 1.0), 1e-6)

    eligible_idx = np.flatnonzero(expected_profit > 0.0)
    if len(eligible_idx) == 0:
        return selected

    efficiency = expected_profit[eligible_idx] / expected_unit_cost[eligible_idx]
    ranked_eligible = eligible_idx[np.argsort(-efficiency, kind="mergesort")]

    max_users = min(len(ranked_eligible), int(np.floor(n * min(1.0, max_target_share))))
    if max_users <= 0:
        return selected
    ranked_eligible = ranked_eligible[:max_users]

    if budget_cap_usd is not None and budget_cap_usd >= 0.0:
        cum_spend = np.cumsum(expected_unit_cost[ranked_eligible])
        within_budget = cum_spend <= float(budget_cap_usd)
        ranked_eligible = ranked_eligible[within_budget]

    selected[ranked_eligible] = True
    return selected


def evaluate_policy_ipw(
    y: np.ndarray,
    t: np.ndarray,
    selected_mask: np.ndarray,
    margin_v: float,
    discount_d: float,
    ad_cost_c: float,
    propensity: float | None = None,
    quadrants: np.ndarray | None = None,
    scale_factor: float = 1.0,
    n_bootstrap: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate realized Holdout net profit, incremental conversions, and spend via IPW."""
    y_arr = np.asarray(y, dtype=np.float64)
    t_arr = np.asarray(t, dtype=np.float64)
    sel = np.asarray(selected_mask, dtype=bool)
    n = len(y_arr)
    e = float(np.mean(t_arr)) if propensity is None else float(propensity)

    psi_profit = np.zeros(n, dtype=np.float64)
    psi_inc_conv = np.zeros(n, dtype=np.float64)
    psi_spend = np.zeros(n, dtype=np.float64)

    if np.any(sel):
        ys = y_arr[sel]
        ts = t_arr[sel]
        psi_profit[sel] = (
            (margin_v - discount_d) * (ys * ts / e)
            - margin_v * (ys * (1.0 - ts) / (1.0 - e))
            - ad_cost_c
        )
        psi_inc_conv[sel] = (ys * ts / e) - (ys * (1.0 - ts) / (1.0 - e))
        psi_spend[sel] = ad_cost_c + discount_d * (ys * ts / e)

    total_profit = float(np.sum(psi_profit)) * scale_factor
    total_inc_conv = float(np.sum(psi_inc_conv)) * scale_factor
    total_spend = float(np.sum(psi_spend)) * scale_factor
    targeted_users = int(round(float(np.sum(sel)) * scale_factor))
    total_users = int(round(n * scale_factor))

    if n <= 250_000 and n_bootstrap > 0:
        rng = np.random.default_rng(seed)
        boot_totals = np.empty(n_bootstrap, dtype=np.float64)
        for b in range(n_bootstrap):
            weights = rng.poisson(1.0, size=n)
            boot_totals[b] = float(np.dot(weights, psi_profit)) * scale_factor
        ci_low = float(np.percentile(boot_totals, 2.5))
        ci_high = float(np.percentile(boot_totals, 97.5))
        se_profit = float(np.std(boot_totals, ddof=1))
    else:
        se_profit = float(np.sqrt(n) * np.std(psi_profit, ddof=1)) * scale_factor
        ci_low = total_profit - 1.96 * se_profit
        ci_high = total_profit + 1.96 * se_profit

    roi_pct = (total_profit / total_spend * 100.0) if total_spend > 0.0 else 0.0
    inc_roas = ((total_profit + total_spend) / total_spend) if total_spend > 0.0 else 0.0

    wasted_sure_spend = 0.0
    sleeping_dog_loss = 0.0
    if quadrants is not None:
        q_arr = np.asarray(quadrants, dtype=object)
        sure_sel = sel & (q_arr == "Sure Things")
        sleep_sel = sel & (q_arr == "Sleeping Dogs")
        wasted_sure_spend = float(np.sum(psi_spend[sure_sel])) * scale_factor
        sleeping_dog_loss = float(np.sum(psi_profit[sleep_sel])) * scale_factor

    return {
        "targeted_users": targeted_users,
        "targeted_share_pct": round(targeted_users / max(1, total_users) * 100.0, 2),
        "realized_inc_conversions": round(total_inc_conv, 2),
        "total_spend_usd": round(total_spend, 2),
        "realized_net_profit_usd": round(total_profit, 2),
        "profit_se_usd": round(se_profit, 2),
        "profit_ci95_low_usd": round(ci_low, 2),
        "profit_ci95_high_usd": round(ci_high, 2),
        "incremental_roi_pct": round(roi_pct, 2),
        "incremental_roas": round(inc_roas, 4),
        "wasted_spend_on_sure_things_usd": round(wasted_sure_spend, 2),
        "sleeping_dog_profit_impact_usd": round(sleeping_dog_loss, 2),
    }


def build_exact_holdout_bins(
    y: np.ndarray,
    t: np.ndarray,
    tau: np.ndarray,
    mu1: np.ndarray,
    mu0: np.ndarray,
    n_tau_bins: int = 60,
    n_mu1_bins: int = 25,
    base_margin_v: float = 100.0,
    base_discount_d: float = 25.0,
    base_ad_cost_c: float = 0.05,
) -> pd.DataFrame:
    """Aggregate 100% of Holdout rows onto a profit-boundary-aligned 2D quantile grid."""
    tau_arr = np.asarray(tau, dtype=np.float64)
    mu1_arr = np.asarray(mu1, dtype=np.float64)
    mu0_arr = np.asarray(mu0, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    t_arr = np.asarray(t, dtype=np.float64)

    ep_base = compute_expected_promo_profit(tau_arr, mu1_arr, base_margin_v, base_discount_d, base_ad_cost_c)
    pos_mask = ep_base > 0.0
    neg_target = max(1, min(25, n_tau_bins // 2))
    pos_target = max(1, n_tau_bins - neg_target)
    neg_bins = max(1, min(neg_target, int(np.sum(~pos_mask))))
    pos_bins = max(1, min(pos_target, int(np.sum(pos_mask))))

    ep_bin = np.zeros(len(ep_base), dtype=np.int16)
    if np.any(~pos_mask):
        ep_bin[~pos_mask] = pd.qcut(pd.Series(ep_base[~pos_mask]).rank(method="first"), q=neg_bins, labels=False).to_numpy(
            dtype=np.int16
        )
    if np.any(pos_mask):
        ep_bin[pos_mask] = np.int16(neg_bins) + pd.qcut(
            pd.Series(ep_base[pos_mask]).rank(method="first"), q=pos_bins, labels=False
        ).to_numpy(dtype=np.int16)

    mu1_bins_eff = max(1, min(n_mu1_bins, len(mu1_arr)))
    mu1_q = pd.qcut(pd.Series(mu1_arr).rank(method="first"), q=mu1_bins_eff, labels=False).to_numpy(dtype=np.int16)

    df = pd.DataFrame(
        {
            "tau_bin": ep_bin,
            "mu1_bin": mu1_q,
            "tau": tau_arr,
            "mu1": mu1_arr,
            "mu0": mu0_arr,
            "yt1": y_arr * t_arr,
            "yt0": y_arr * (1.0 - t_arr),
        }
    )
    grouped = (
        df.groupby(["tau_bin", "mu1_bin"], as_index=False)
        .agg(
            n_users=("tau", "size"),
            mean_tau=("tau", "mean"),
            mean_mu1=("mu1", "mean"),
            mean_mu0=("mu0", "mean"),
            sum_y_t1=("yt1", "sum"),
            sum_y_t0=("yt0", "sum"),
        )
        .reset_index(drop=True)
    )
    return grouped


def build_propensity_frontier_bins(
    y: np.ndarray,
    t: np.ndarray,
    prop_score: np.ndarray,
    n_bins: int = 100,
) -> pd.DataFrame:
    """Aggregate 100% of Holdout rows into 100 Propensity-score descending quantile bins."""
    y_arr = np.asarray(y, dtype=np.float64)
    t_arr = np.asarray(t, dtype=np.float64)
    p_arr = np.asarray(prop_score, dtype=np.float64)

    # Bin 0 = highest propensity percentile (top 1%)
    rank_desc = pd.Series(-p_arr).rank(method="first")
    p_bin = pd.qcut(rank_desc, q=n_bins, labels=False).to_numpy(dtype=np.int16)

    df = pd.DataFrame(
        {
            "prop_bin": p_bin,
            "n_users": np.ones(len(y_arr), dtype=np.int64),
            "yt1": y_arr * t_arr,
            "yt0": y_arr * (1.0 - t_arr),
        }
    )
    return (
        df.groupby("prop_bin", as_index=False)
        .agg(
            n_users=("n_users", "sum"),
            sum_y_t1=("yt1", "sum"),
            sum_y_t0=("yt0", "sum"),
        )
        .sort_values("prop_bin")
        .reset_index(drop=True)
    )


def evaluate_policy_on_bins(
    bins_df: pd.DataFrame,
    margin_v: float,
    discount_d: float,
    ad_cost_c: float,
    max_target_share: float = 1.0,
    budget_cap_usd: float | None = None,
    propensity_e: float = 0.85,
    mu0_sure_thing_cutoff: float | None = None,
) -> dict[str, Any]:
    """Simulate exact full-Holdout policy optimization on pre-aggregated 2D quantile bins."""
    n_users = bins_df["n_users"].to_numpy(dtype=np.float64)
    total_users = float(np.sum(n_users))
    tau = bins_df["mean_tau"].to_numpy(dtype=np.float64)
    mu1 = bins_df["mean_mu1"].to_numpy(dtype=np.float64)
    mu0 = bins_df["mean_mu0"].to_numpy(dtype=np.float64)
    sum_yt1 = bins_df["sum_y_t1"].to_numpy(dtype=np.float64)
    sum_yt0 = bins_df["sum_y_t0"].to_numpy(dtype=np.float64)

    e = float(propensity_e)
    exp_profit = compute_expected_promo_profit(tau, mu1, margin_v, discount_d, ad_cost_c)
    exp_unit_cost = np.maximum(ad_cost_c + discount_d * np.clip(mu1, 0.0, 1.0), 1e-6)
    quads = classify_persuasion_quadrants(tau, mu0, exp_profit, mu0_sure_thing_cutoff=mu0_sure_thing_cutoff)

    bin_profit = (
        (margin_v - discount_d) * (sum_yt1 / e)
        - margin_v * (sum_yt0 / (1.0 - e))
        - ad_cost_c * n_users
    )
    bin_inc_conv = (sum_yt1 / e) - (sum_yt0 / (1.0 - e))
    bin_spend = ad_cost_c * n_users + discount_d * (sum_yt1 / e)

    weights = np.zeros(len(bins_df), dtype=np.float64)
    if max_target_share > 0.0:
        eligible = np.flatnonzero(exp_profit > 0.0)
        if len(eligible) > 0:
            eff = exp_profit[eligible] / exp_unit_cost[eligible]
            ranked = eligible[np.argsort(-eff, kind="mergesort")]
            max_users = total_users * min(1.0, max_target_share)
            cum_u = 0.0
            cum_s = 0.0
            for idx in ranked:
                bu = n_users[idx]
                bs = bu * exp_unit_cost[idx]
                frac_u = 1.0
                if cum_u + bu > max_users:
                    frac_u = min(frac_u, max(0.0, (max_users - cum_u) / bu))
                if budget_cap_usd is not None and budget_cap_usd >= 0.0 and cum_s + bs > budget_cap_usd:
                    frac_u = min(frac_u, max(0.0, (budget_cap_usd - cum_s) / max(bs, 1e-9)))
                if frac_u <= 0.0:
                    break
                weights[idx] = frac_u
                cum_u += bu * frac_u
                cum_s += bs * frac_u
                if frac_u < 1.0:
                    break

    total_profit = float(np.dot(weights, bin_profit))
    total_inc_conv = float(np.dot(weights, bin_inc_conv))
    total_spend = float(np.dot(weights, bin_spend))
    targeted_users = int(round(float(np.dot(weights, n_users))))

    sure_mask = quads == "Sure Things"
    blanket_sure_waste = float(np.sum(bin_spend[sure_mask]))
    opt_sure_waste = float(np.dot(weights[sure_mask], bin_spend[sure_mask]))

    roi_pct = (total_profit / total_spend * 100.0) if total_spend > 0.0 else 0.0
    inc_roas = ((total_profit + total_spend) / total_spend) if total_spend > 0.0 else 0.0

    blanket_profit = float(np.sum(bin_profit))
    blanket_spend = float(np.sum(bin_spend))
    return {
        "targeted_users": targeted_users,
        "targeted_share_pct": round(targeted_users / max(1.0, total_users) * 100.0, 2),
        "realized_inc_conversions": round(total_inc_conv, 2),
        "total_spend_usd": round(total_spend, 2),
        "realized_net_profit_usd": round(total_profit, 2),
        "incremental_roi_pct": round(roi_pct, 2),
        "incremental_roas": round(inc_roas, 4),
        "wasted_spend_on_sure_things_usd": round(opt_sure_waste, 2),
        "blanket_net_profit_usd": round(blanket_profit, 2),
        "blanket_spend_usd": round(blanket_spend, 2),
        "blanket_sure_things_waste_usd": round(blanket_sure_waste, 2),
    }


def evaluate_propensity_on_bins(
    prop_bins_df: pd.DataFrame,
    margin_v: float,
    discount_d: float,
    ad_cost_c: float,
    target_share: float = 0.20,
    propensity_e: float = 0.85,
) -> dict[str, Any]:
    """Evaluate Propensity Top-K% benchmark across full 2.80M Holdout propensity bins."""
    n_users = prop_bins_df["n_users"].to_numpy(dtype=np.float64)
    total_users = float(np.sum(n_users))
    sum_yt1 = prop_bins_df["sum_y_t1"].to_numpy(dtype=np.float64)
    sum_yt0 = prop_bins_df["sum_y_t0"].to_numpy(dtype=np.float64)
    e = float(propensity_e)

    target_users = total_users * min(1.0, max(0.0, target_share))
    weights = np.zeros(len(prop_bins_df), dtype=np.float64)
    cum_u = 0.0
    for idx in range(len(prop_bins_df)):
        bu = n_users[idx]
        if cum_u >= target_users:
            break
        frac = min(1.0, (target_users - cum_u) / bu)
        weights[idx] = frac
        cum_u += bu * frac

    bin_profit = (
        (margin_v - discount_d) * (sum_yt1 / e)
        - margin_v * (sum_yt0 / (1.0 - e))
        - ad_cost_c * n_users
    )
    bin_spend = ad_cost_c * n_users + discount_d * (sum_yt1 / e)

    total_profit = float(np.dot(weights, bin_profit))
    total_spend = float(np.dot(weights, bin_spend))
    return {
        "targeted_users": int(round(float(np.dot(weights, n_users)))),
        "targeted_share_pct": round(float(np.dot(weights, n_users)) / max(1.0, total_users) * 100.0, 2),
        "total_spend_usd": round(total_spend, 2),
        "realized_net_profit_usd": round(total_profit, 2),
        "incremental_roi_pct": round((total_profit / total_spend * 100.0) if total_spend > 0.0 else 0.0, 2),
    }


def run_confounding_stress_test(
    y: np.ndarray,
    t: np.ndarray,
    tau_pred: np.ndarray,
    mu1_pred: np.ndarray,
    margin_v: float,
    discount_d: float,
    ad_cost_c: float,
    propensity: float | None = None,
    n_draws: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Stress-test policy profit and Qini by perturbing predicted scores on intact RCT Holdout."""
    rng = np.random.default_rng(seed)
    y_arr = np.asarray(y, dtype=np.float64)
    t_arr = np.asarray(t, dtype=np.float64)
    tau_arr = np.asarray(tau_pred, dtype=np.float64)
    mu1_arr = np.asarray(mu1_pred, dtype=np.float64)
    e = float(np.mean(t_arr)) if propensity is None else float(propensity)

    base_sel = optimize_budget_constrained_policy(tau_arr, mu1_arr, margin_v, discount_d, ad_cost_c)
    base_eval = evaluate_policy_ipw(y_arr, t_arr, base_sel, margin_v, discount_d, ad_cost_c, propensity=e, n_bootstrap=0)
    base_qini = compute_ipw_qini_curve(y_arr, t_arr, tau_arr, propensity=e)

    draw_results: list[dict[str, float]] = []
    for d in range(n_draws):
        # Simulate unmeasured confounding & model estimation noise on predicted scores only,
        # while evaluating strictly against the intact unconfounded Holdout ground truth.
        tau_noisy = tau_arr * rng.normal(1.0, 0.20, size=len(tau_arr))
        mu1_noisy = np.clip(mu1_arr * rng.normal(1.0, 0.15, size=len(mu1_arr)), 0.0, 1.0)
        sel_d = optimize_budget_constrained_policy(tau_noisy, mu1_noisy, margin_v, discount_d, ad_cost_c)
        ev_d = evaluate_policy_ipw(y_arr, t_arr, sel_d, margin_v, discount_d, ad_cost_c, propensity=e, n_bootstrap=0)
        qini_d = compute_ipw_qini_curve(y_arr, t_arr, tau_noisy, propensity=e)
        draw_results.append(
            {
                "draw": d + 1,
                "net_profit_usd": ev_d["realized_net_profit_usd"],
                "qini_gain_per_1k": qini_d["qini_gain_per_1k"],
                "targeted_share_pct": ev_d["targeted_share_pct"],
            }
        )

    mean_profit = float(np.mean([r["net_profit_usd"] for r in draw_results]))
    mean_qini = float(np.mean([r["qini_gain_per_1k"] for r in draw_results]))
    profit_delta_pct = (
        (mean_profit - base_eval["realized_net_profit_usd"])
        / max(1.0, abs(base_eval["realized_net_profit_usd"]))
        * 100.0
    )

    return {
        "n_draws": n_draws,
        "perturbation_spec": "Intact 2.80M Holdout ground truth; multiplicative score noise N(1, 0.20)*tau & N(1, 0.15)*mu1",
        "baseline_net_profit_usd": base_eval["realized_net_profit_usd"],
        "stressed_mean_net_profit_usd": round(mean_profit, 2),
        "profit_shift_pct": round(profit_delta_pct, 2),
        "baseline_qini_gain_per_1k": base_qini["qini_gain_per_1k"],
        "stressed_mean_qini_gain_per_1k": round(mean_qini, 6),
        "draws": draw_results,
    }


def main() -> None:
    """Quick CLI verification of optimizer sanity on synthetic RCT inputs."""
    rng = np.random.default_rng(42)
    n = 5000
    t = (rng.random(n) < 0.85).astype(np.float64)
    mu0 = rng.uniform(0.001, 0.01, size=n)
    tau = rng.normal(0.001, 0.003, size=n)
    mu1 = np.clip(mu0 + tau, 0.0, 1.0)
    p_y = np.where(t == 1, mu1, mu0)
    y = (rng.random(n) < p_y).astype(np.float64)
    sel = optimize_budget_constrained_policy(tau, mu1, margin_v=100.0, discount_d=25.0, ad_cost_c=0.05)
    res = evaluate_policy_ipw(y, t, sel, margin_v=100.0, discount_d=25.0, ad_cost_c=0.05)
    print("[policy_optimizer] Sanity test:", res)


if __name__ == "__main__":
    main()
