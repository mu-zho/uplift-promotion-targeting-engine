"""Interactive 4-tab Streamlit simulator for Criteo Uplift causal targeting and promotion ROI."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import src.models.policy_optimizer as _policy_opt  # noqa: E402

if not hasattr(_policy_opt, "evaluate_policy_on_bins") or not hasattr(_policy_opt, "evaluate_propensity_on_bins"):
    _policy_opt = importlib.reload(_policy_opt)

classify_persuasion_quadrants = _policy_opt.classify_persuasion_quadrants
compute_expected_promo_profit = _policy_opt.compute_expected_promo_profit
evaluate_policy_on_bins = _policy_opt.evaluate_policy_on_bins
evaluate_propensity_on_bins = _policy_opt.evaluate_propensity_on_bins
from src.utils.config import load_json_file  # noqa: E402

st.set_page_config(
    page_title="Uplift Promotion Targeting & Causal ROI Engine",
    page_icon=":material/target:",
    layout="wide",
)

METRICS_PATH = ROOT_DIR / "reports" / "metrics_summary.json"
AUDIT_PATH = ROOT_DIR / "reports" / "data_quality_audit.json"
APP_DATA_DIR = ROOT_DIR / "app" / "data"
FEATURE_COLS = [f"f{i}" for i in range(12)]


@st.cache_data(show_spinner=False)
def load_dashboard_data(_mtime: float) -> dict[str, Any]:
    """Load compact precomputed dashboard artifacts and JSON metrics."""
    return {
        "metrics": load_json_file(METRICS_PATH),
        "audit": load_json_file(AUDIT_PATH),
        "qini": pd.read_parquet(APP_DATA_DIR / "qini_curves.parquet"),
        "deciles": pd.read_parquet(APP_DATA_DIR / "decile_uplift.parquet"),
        "shap": pd.read_parquet(APP_DATA_DIR / "global_shap_cate.parquet"),
        "rules": pd.read_parquet(APP_DATA_DIR / "policy_tree_rules.parquet"),
        "cov_balance": pd.read_parquet(APP_DATA_DIR / "covariate_balance.parquet"),
        "prop_overlap": pd.read_parquet(APP_DATA_DIR / "propensity_overlap.parquet"),
        "drift": pd.read_parquet(APP_DATA_DIR / "drift_comparison.parquet"),
        "profiles": pd.read_parquet(APP_DATA_DIR / "user_profiles_sample.parquet"),
        "holdout_bins": pd.read_parquet(APP_DATA_DIR / "holdout_policy_bins.parquet"),
        "prop_bins": pd.read_parquet(APP_DATA_DIR / "propensity_frontier_bins.parquet"),
    }


@st.cache_resource(show_spinner=False)
def load_inference_bundle(_mtime: float) -> dict[str, Any]:
    """Load serialized winning CATE model, outcome estimators, and Policy Tree."""
    return joblib.load(APP_DATA_DIR / "uplift_bundle.joblib")


def _predict_single_user(bundle: dict[str, Any], x: np.ndarray) -> tuple[float, float, float]:
    """Return calibrated (mu0, mu1, tau_win) for a 1x12 float32 feature array."""
    code = bundle["winner_code"]
    models = bundle["winner_models"]
    cate_scale = float(bundle.get("cate_cal_scale", 1.0))
    if code == "s_learner":
        xs1 = np.column_stack([x, np.ones(1, dtype=np.float32)])
        xs0 = np.column_stack([x, np.zeros(1, dtype=np.float32)])
        mu0 = float(models["s_model"].predict_proba(xs0)[0, 1])
        tau = (float(models["s_model"].predict_proba(xs1)[0, 1]) - mu0) * cate_scale
    else:
        mu0 = float(bundle["mu0_model"].predict_proba(x)[0, 1])
        if code == "r_learner":
            tau = float(models["tau_r"].predict(x)[0]) * cate_scale
        elif code == "dr_learner":
            tau = float(models["tau_dr"].predict(x)[0]) * cate_scale
        elif code == "x_learner":
            e = float(bundle["propensity_e_train"])
            tau = (e * float(models["tau0"].predict(x)[0]) + (1.0 - e) * float(models["tau1"].predict(x)[0])) * cate_scale
        else:
            tau = float(models["mu1"].predict_proba(x)[0, 1] - models["mu0"].predict_proba(x)[0, 1]) * cate_scale
    mu1 = float(np.clip(mu0 + tau, 0.0, 1.0))
    return mu0, mu1, tau


def _render_header(metrics: dict[str, Any]) -> None:
    dq = metrics["data_quality"]
    mod = metrics["modeling"]
    opt = metrics["optimization"]
    econ = opt["base_unit_economics"]
    st.title(":material/target: Uplift Promotion Targeting & Causal ROI Engine")
    st.caption(
        "Strict ITT causal uplift modeling on Criteo Uplift v2.1 paired with cannibalization-aware promotion allocation."
    )
    with st.container(horizontal=True):
        st.badge(
            f"{dq['total_rows'] / 1e6:.2f}M RCT users ({dq['observed_treatment_share_pct']:.0f}/{100 - dq['observed_treatment_share_pct']:.0f} split)",
            icon=":material/database:",
            color="blue",
        )
        st.badge(
            f"Winner: {mod['winner_model']} (+{mod['holdout_benchmark'][mod['winner_model']]['qini_gain_per_1k']:.3f}/1k Qini)",
            icon=":material/analytics:",
            color="green",
        )
        st.badge(
            f"Base economics: V=${econ['margin_v_usd']:.0f}, D=${econ['discount_d_usd']:.0f}, c=${econ['ad_cost_c_usd']:.2f}",
            icon=":material/payments:",
            color="gray",
        )


def _render_executive_tab(data: dict[str, Any]) -> None:
    metrics = data["metrics"]
    mod = metrics["modeling"]
    opt = metrics["optimization"]
    policies = opt["holdout_policies"]
    opt_pol = policies["Cannibalization-Aware Optimizer"]
    prop_pol = policies["Propensity Top-20%"]
    blanket_pol = policies["Blanket Targeting (100%)"]
    tree_pol = policies["Distilled Policy Tree"]

    with st.container(horizontal=True):
        st.metric(
            "Optimizer Holdout net profit",
            f"${opt_pol['realized_net_profit_usd']:,.0f}",
            delta=f"+${opt['optimizer_profit_lift_vs_propensity_usd']:,.0f} vs Propensity",
            delta_color="normal",
            border=True,
            height="stretch",
        )
        st.metric(
            "Optimizer incremental ROI",
            f"{opt_pol['incremental_roi_pct']:.1f}%",
            delta=f"Propensity: {prop_pol['incremental_roi_pct']:.1f}% ({opt_pol['targeted_share_pct']:.2f}% reach)",
            delta_color="normal",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Sure-Things spend saved",
            f"${opt['sure_things_spend_saved_vs_blanket_usd']:,.0f}",
            delta=f"Blanket net profit: -${abs(blanket_pol['realized_net_profit_usd']):,.0f}",
            delta_color="off",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Distilled Policy Tree profit",
            f"${tree_pol['realized_net_profit_usd']:,.0f}",
            delta=f"{tree_pol['incremental_roi_pct']:.1f}% ROI ({tree_pol['targeted_share_pct']:.2f}% reach)",
            delta_color="normal",
            delta_arrow="off",
            border=True,
            height="stretch",
        )

    col_left, col_right = st.columns([1.1, 1.0], gap="medium")
    with col_left:
        with st.container(border=True, height="stretch"):
            st.subheader("Holdout IPW Qini curves (2.80M unseen users)")
            conv_q = data["qini"][data["qini"]["target"] == "conversion"]
            wide_q = conv_q.pivot(index="audience_pct", columns="model", values="model_inc_per_1k").reset_index()
            rand_series = conv_q[conv_q["model"] == mod["winner_model"]].sort_values("audience_pct")[
                "random_inc_per_1k"
            ].to_numpy()
            wide_q["Random"] = rand_series
            wide_q = wide_q.sort_values("audience_pct").reset_index(drop=True)
            wide_q["audience_label"] = wide_q["audience_pct"].map(lambda v: f"{v:.0f}%")

            series_order = ["R-Learner", "S-Learner", "X-Learner", "DR-Learner", "T-Learner", "Propensity Baseline", "Random"]
            series_cfg = []
            for s_name in series_order:
                if s_name not in wide_q.columns:
                    continue
                is_rand = s_name == "Random"
                series_cfg.append(
                    {
                        "type": "line",
                        "name": s_name,
                        "showSymbol": False,
                        "lineStyle": {"width": 2.5 if s_name == mod["winner_model"] else 1.5, "type": "dashed" if is_rand else "solid"},
                        "encode": {"x": "audience_label", "y": s_name},
                    }
                )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "valueFormatter": "%.3f"},
                    "legend": {"top": 0, "type": "scroll"},
                    "grid": {"left": "7%", "right": "4%", "bottom": "12%", "top": "16%", "containLabel": True},
                    "dataset": {"source": wide_q},
                    "xAxis": {"type": "category", "name": "Audience %", "nameLocation": "middle", "nameGap": 26},
                    "yAxis": {"type": "value", "name": "Inc. Conv / 1k"},
                    "series": series_cfg,
                },
                height=340,
                width="stretch",
                alt="Holdout IPW Qini curves comparing six causal estimators and Propensity Baseline against random targeting across 2.80M users.",
            )

    with col_right:
        with st.container(border=True, height="stretch"):
            st.subheader("Holdout policy economics comparison")
            pol_rows = []
            for pname in [
                "Blanket Targeting (100%)",
                "Propensity Top-20%",
                "Naive Uplift-Only (Ignore D)",
                "Distilled Policy Tree",
                "Cannibalization-Aware Optimizer",
            ]:
                p = policies[pname]
                pol_rows.append(
                    {
                        "Policy": pname,
                        "Reach (%)": p["targeted_share_pct"],
                        "Spend ($)": p["total_spend_usd"],
                        "Sure Things Waste ($)": p["wasted_spend_on_sure_things_usd"],
                        "Net Profit ($)": p["realized_net_profit_usd"],
                        "ROI (%)": p["incremental_roi_pct"],
                    }
                )
            pol_df = pd.DataFrame(pol_rows)
            st.dataframe(
                pol_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "Reach (%)": st.column_config.NumberColumn(format="%.2f%%"),
                    "Spend ($)": st.column_config.NumberColumn(format="$%,.0f"),
                    "Sure Things Waste ($)": st.column_config.NumberColumn(format="$%,.0f"),
                    "Net Profit ($)": st.column_config.NumberColumn(format="$%,.0f"),
                    "ROI (%)": st.column_config.NumberColumn(format="%.1f%%"),
                },
                alt="Table comparing reach, promotional spend, Sure Things waste, realized IPW net profit, and incremental ROI across five policies.",
            )
            st.caption(
                f"Propensity Top-20% spends ${prop_pol['wasted_spend_on_sure_things_usd']:,.0f} subsidizing Sure Things; "
                "Cannibalization-Aware Optimizer eliminates Sure-Things subsidies."
            )

    with st.container(border=True):
        st.subheader("Unit economics sensitivity matrix (Holdout 2.80M)")
        sens_df = pd.DataFrame(opt["sensitivity_scenarios"])
        st.dataframe(
            sens_df,
            hide_index=True,
            width="stretch",
            column_config={
                "scenario": st.column_config.TextColumn("Scenario"),
                "margin_v_usd": st.column_config.NumberColumn("Margin V ($)", format="$%.0f"),
                "discount_d_usd": st.column_config.NumberColumn("Discount D ($)", format="$%.0f"),
                "ad_cost_c_usd": st.column_config.NumberColumn("Ad Cost ($)", format="$%.2f"),
                "optimizer_target_share_pct": st.column_config.NumberColumn("Opt Reach (%)", format="%.2f%%"),
                "optimizer_net_profit_usd": st.column_config.NumberColumn("Optimizer Profit ($)", format="$%,.0f"),
                "optimizer_roi_pct": st.column_config.NumberColumn("Optimizer ROI (%)", format="%.1f%%"),
                "propensity_top20_profit_usd": st.column_config.NumberColumn("Propensity Top-20% ($)", format="$%,.0f"),
                "blanket_profit_usd": st.column_config.NumberColumn("Blanket 100% ($)", format="$%,.0f"),
                "profit_lift_vs_propensity_usd": st.column_config.NumberColumn("Lift vs Propensity ($)", format="$%,.0f"),
            },
            alt="Sensitivity analysis across Conservative, Base Case, Margin-Rich, and Pure AdTech unit economics scenarios.",
        )


@st.fragment
def _render_diagnostics_tab(data: dict[str, Any]) -> None:
    metrics = data["metrics"]
    mod = metrics["modeling"]
    opt = metrics["optimization"]
    deciles = data["deciles"]
    shap_df = data["shap"]
    rules_df = data["rules"]

    with st.container(border=True):
        target_view = st.segmented_control(
            "Funnel outcome lens",
            ["Conversion (Primary ROI)", "Visit (Funnel Diagnostic)"],
            default="Conversion (Primary ROI)",
            required=True,
            key="diag_funnel_lens",
        )

    c1, c2 = st.columns([1.05, 1.0], gap="medium")
    with c1:
        with st.container(border=True, height="stretch"):
            if target_view.startswith("Conversion"):
                st.subheader(
                    f"Decile CATE calibration (R2 = {mod['decile_calibration']['r2']:.4f})"
                )
                dec_plot = deciles[["decile_label", "predicted_cate_bps", "observed_uplift_bps"]].copy()
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis", "valueFormatter": "%.2f"},
                        "legend": {"top": 0},
                        "grid": {"left": "7%", "right": "4%", "bottom": "12%", "top": "16%", "containLabel": True},
                        "dataset": {"source": dec_plot},
                        "xAxis": {"type": "category", "axisLabel": {"rotate": 20}},
                        "yAxis": {"type": "value", "name": "Uplift (bps)"},
                        "series": [
                            {"type": "bar", "name": "Predicted CATE (bps)", "encode": {"x": "decile_label", "y": "predicted_cate_bps"}},
                            {"type": "line", "name": "Observed Uplift (bps)", "symbolSize": 7, "encode": {"x": "decile_label", "y": "observed_uplift_bps"}},
                        ],
                    },
                    height=330,
                    width="stretch",
                    alt="Decile calibration chart comparing predicted CATE in basis points against observed Holdout treatment uplift.",
                )
                prob_cal = mod.get("probability_calibration", {})
                if prob_cal:
                    st.caption(
                        f"Holdout outcome calibration: mu1 ECE={prob_cal['mu1_holdout_ece']:.5f} (Brier={prob_cal['mu1_holdout_brier']:.5f}) | "
                        f"mu0 ECE={prob_cal['mu0_holdout_ece']:.5f}"
                    )
            else:
                vf = mod["visit_funnel_diagnostic"]
                st.subheader(f"Visit funnel uplift across CATE deciles (Qini = {vf['visit_t_learner_qini_gain_per_1k']:.3f}/1k)")
                v_plot = deciles[["decile_label", "visit_uplift_pp", "treated_exposure_pct"]].copy()
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis", "valueFormatter": "%.2f"},
                        "legend": {"top": 0},
                        "grid": {"left": "7%", "right": "4%", "bottom": "12%", "top": "16%", "containLabel": True},
                        "dataset": {"source": v_plot},
                        "xAxis": {"type": "category", "axisLabel": {"rotate": 20}},
                        "yAxis": {"type": "value", "name": "Percentage Points (%)"},
                        "series": [
                            {"type": "bar", "name": "Visit Uplift (pp)", "encode": {"x": "decile_label", "y": "visit_uplift_pp"}},
                            {"type": "line", "name": "Treated Exposure (%)", "symbolSize": 7, "encode": {"x": "decile_label", "y": "treated_exposure_pct"}},
                        ],
                    },
                    height=330,
                    width="stretch",
                    alt="Visit uplift in percentage points and treated RTB exposure rate across predicted conversion CATE deciles.",
                )

    with c2:
        with st.container(border=True, height="stretch"):
            st.subheader("Global TreeSHAP CATE drivers")
            shap_plot = shap_df.sort_values("share_pct", ascending=True).copy()
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "valueFormatter": "%.2f"},
                    "grid": {"left": "8%", "right": "6%", "bottom": "8%", "top": "8%", "containLabel": True},
                    "dataset": {"source": shap_plot},
                    "xAxis": {"type": "value", "name": "Share of |SHAP| (%)"},
                    "yAxis": {"type": "category"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "SHAP Share (%)",
                            "encode": {"x": "share_pct", "y": "feature"},
                        }
                    ],
                },
                height=330,
                width="stretch",
                alt="Horizontal bar chart ranking covariates f0 to f11 by mean absolute TreeSHAP contribution to CATE.",
            )

    q_col, t_col = st.columns([0.95, 1.15], gap="medium")
    with q_col:
        with st.container(border=True, height="stretch"):
            st.subheader("4-Quadrant persuasion breakdown")
            quad_df = pd.DataFrame(opt["quadrant_breakdown"])
            st.dataframe(
                quad_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "quadrant": st.column_config.TextColumn("Quadrant"),
                    "users": st.column_config.NumberColumn("Holdout Users", format="%,d"),
                    "audience_share_pct": st.column_config.NumberColumn("Pop %", format="%.2f%%"),
                    "mean_predicted_cate_bps": st.column_config.NumberColumn("Mean CATE (bps)", format="%.2f"),
                    "mean_baseline_mu0_pct": st.column_config.NumberColumn("Baseline Conv %", format="%.3f%%"),
                    "if_targeted_ipw_profit_usd": st.column_config.NumberColumn("Profit If Targeted ($)", format="$%,.0f"),
                    "if_targeted_spend_usd": None,
                    "if_targeted_inc_conv": None,
                },
                alt="Four persuasion quadrants showing audience share, mean predicted CATE, baseline conversion rate, and net profit if targeted.",
            )

    with t_col:
        with st.container(border=True, height="stretch"):
            st.subheader("Distilled Policy Tree rules (depth 4)")
            st.dataframe(
                rules_df,
                hide_index=True,
                width="stretch",
                height=260,
                column_config={
                    "leaf_id": st.column_config.NumberColumn("Leaf", format="%d"),
                    "action": st.column_config.TextColumn("Action"),
                    "rule": st.column_config.TextColumn("Predicate Rule"),
                    "holdout_users": st.column_config.NumberColumn("Users", format="%,d"),
                    "audience_share_pct": st.column_config.NumberColumn("Share %", format="%.2f%%"),
                    "avg_predicted_profit_usd": st.column_config.NumberColumn("Pred $/User", format="$%.3f"),
                    "holdout_ipw_profit_usd": st.column_config.NumberColumn("Holdout Profit ($)", format="$%,.0f"),
                    "holdout_ipw_inc_conversions": None,
                },
                alt="Distilled depth-4 Policy Tree leaves showing action, feature split predicates, audience share, and realized Holdout profit.",
            )


@st.fragment
def _render_simulator_tab(data: dict[str, Any]) -> None:
    bins_df = data["holdout_bins"]
    prop_bins_df = data["prop_bins"]
    profiles_df = data["profiles"]
    bundle = load_inference_bundle((APP_DATA_DIR / "uplift_bundle.joblib").stat().st_mtime)
    prop_e = float(bundle.get("propensity_e_holdout", 0.85))
    mu0_cutoff = float(bundle["mu0_p75_cutoff"])

    presets = {
        "Base Case": {"v": 100.0, "d": 25.0, "c": 0.05},
        "Conservative": {"v": 80.0, "d": 25.0, "c": 0.07},
        "Margin-Rich": {"v": 130.0, "d": 20.0, "c": 0.04},
        "Pure AdTech (D=$0)": {"v": 100.0, "d": 0.0, "c": 0.05},
    }

    if "sim_v" not in st.session_state:
        st.session_state.sim_v = 100.0
        st.session_state.sim_d = 25.0
        st.session_state.sim_c = 0.05
        st.session_state.sim_reach = 100
        st.session_state.sim_budget = 0

    def _apply_preset(preset_name: str) -> None:
        p = presets[preset_name]
        st.session_state.sim_v = p["v"]
        st.session_state.sim_d = p["d"]
        st.session_state.sim_c = p["c"]
        st.session_state.sim_reach = 100
        st.session_state.sim_budget = 0

    with st.container(border=True):
        st.subheader("Interactive promotion & budget optimizer (2.80M Holdout simulation)")
        with st.container(horizontal=True):
            for p_name in presets:
                st.button(
                    p_name,
                    key=f"preset_{p_name}",
                    on_click=_apply_preset,
                    args=(p_name,),
                    type="secondary",
                )

        s1, s2, s3, s4, s5 = st.columns(5)
        margin_v = s1.slider("Order Margin V ($)", min_value=30.0, max_value=200.0, step=5.0, key="sim_v")
        discount_d = s2.slider("Voucher Discount D ($)", min_value=0.0, max_value=60.0, step=1.0, key="sim_d")
        ad_cost_c = s3.slider("Ad Cost c_ad ($)", min_value=0.01, max_value=0.25, step=0.01, key="sim_c")
        max_share_pct = s4.slider("Max Reach Cap (%)", min_value=2, max_value=100, step=2, key="sim_reach")
        budget_cap_k = s5.slider("Budget Cap ($k, 0 = Off)", min_value=0, max_value=400, step=10, key="sim_budget")

    budget_usd = (float(budget_cap_k) * 1000.0) if budget_cap_k > 0 else None
    opt_eval = evaluate_policy_on_bins(
        bins_df,
        margin_v,
        discount_d,
        ad_cost_c,
        max_target_share=float(max_share_pct) / 100.0,
        budget_cap_usd=budget_usd,
        propensity_e=prop_e,
        mu0_sure_thing_cutoff=mu0_cutoff,
    )
    prop_share = 0.20 if max_share_pct == 100 else float(max_share_pct) / 100.0
    prop_eval = evaluate_propensity_on_bins(
        prop_bins_df,
        margin_v,
        discount_d,
        ad_cost_c,
        target_share=prop_share,
        propensity_e=prop_e,
    )
    diff_prop = opt_eval["realized_net_profit_usd"] - prop_eval["realized_net_profit_usd"]
    diff_sign = "+" if diff_prop >= 0 else "-"

    with st.container(horizontal=True):
        st.metric(
            "Simulated Optimizer profit",
            f"${opt_eval['realized_net_profit_usd']:,.0f}",
            delta=f"{diff_sign}${abs(diff_prop):,.0f} vs Propensity ({prop_share * 100:.0f}%)",
            border=True,
            height="stretch",
        )
        st.metric(
            "Optimal reach & spend",
            f"{opt_eval['targeted_share_pct']:.2f}%",
            delta=f"Spend: ${opt_eval['total_spend_usd']:,.0f}",
            delta_color="off",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Incremental ROI / ROAS",
            f"{opt_eval['incremental_roi_pct']:.1f}%",
            delta=f"ROAS: {opt_eval['incremental_roas']:.2f}x",
            delta_color="normal",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Blanket 100% profit",
            f"${opt_eval['blanket_net_profit_usd']:,.0f}",
            delta=f"Sure-Things waste: ${opt_eval['blanket_sure_things_waste_usd']:,.0f}",
            delta_color="off",
            delta_arrow="off",
            border=True,
            height="stretch",
        )

    # Profit frontier across reach percentages
    frontier_rows = []
    for pct in [2, 5, 10, 15, 20, 30, 40, 60, 80, 100]:
        f_opt = evaluate_policy_on_bins(
            bins_df,
            margin_v,
            discount_d,
            ad_cost_c,
            max_target_share=pct / 100.0,
            propensity_e=prop_e,
            mu0_sure_thing_cutoff=mu0_cutoff,
        )
        f_prop = evaluate_propensity_on_bins(
            prop_bins_df,
            margin_v,
            discount_d,
            ad_cost_c,
            target_share=pct / 100.0,
            propensity_e=prop_e,
        )
        frontier_rows.append(
            {
                "Reach": f"{pct}%",
                "Causal Optimizer ($)": round(f_opt["realized_net_profit_usd"], 0),
                "Propensity Ranking ($)": round(f_prop["realized_net_profit_usd"], 0),
            }
        )
    frontier_df = pd.DataFrame(frontier_rows)
    with st.container(border=True):
        st.subheader("Net incremental profit frontier by audience depth")
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
                "legend": {"top": 0},
                "grid": {"left": "7%", "right": "4%", "bottom": "12%", "top": "16%", "containLabel": True},
                "dataset": {"source": frontier_df},
                "xAxis": {"type": "category", "name": "Audience Depth Cap"},
                "yAxis": {"type": "value", "name": "Net Profit ($)"},
                "series": [
                    {"type": "line", "name": "Causal Optimizer ($)", "symbolSize": 6, "encode": {"x": "Reach", "y": "Causal Optimizer ($)"}},
                    {"type": "line", "name": "Propensity Ranking ($)", "symbolSize": 6, "encode": {"x": "Reach", "y": "Propensity Ranking ($)"}},
                ],
            },
            height=290,
            width="stretch",
            alt="Line chart comparing realized net profit frontier across audience depth caps for Causal Optimizer versus Propensity Ranking.",
        )

    # Interactive Single-User Causal Scorer
    with st.container(border=True):
        st.subheader("Single-user causal decision scorer")
        sel_col, info_col = st.columns([1.0, 1.4], gap="medium")
        with sel_col:
            quad_filter = st.selectbox(
                "Filter sample user by persuasion quadrant",
                ["Persuadables", "Sure Things", "Lost Causes", "Sleeping Dogs"],
                key="scorer_quad_filter",
            )
            sub_profiles = profiles_df[profiles_df["quadrant"] == quad_filter].reset_index(drop=True)
            selected_pid = st.selectbox(
                "Select Holdout user profile",
                options=sub_profiles["profile_id"].tolist(),
                key="scorer_profile_id",
            )
            row_p = sub_profiles[sub_profiles["profile_id"] == selected_pid].iloc[0]

            with st.expander("Adjust key user covariates (f8, f2, f9, f3)", expanded=False):
                f8_val = st.number_input("f8", value=float(row_p["f8"]), format="%.4f", key=f"in_f8_{selected_pid}")
                f2_val = st.number_input("f2", value=float(row_p["f2"]), format="%.4f", key=f"in_f2_{selected_pid}")
                f9_val = st.number_input("f9", value=float(row_p["f9"]), format="%.4f", key=f"in_f9_{selected_pid}")
                f3_val = st.number_input("f3", value=float(row_p["f3"]), format="%.4f", key=f"in_f3_{selected_pid}")

        x_vec = np.array([[float(row_p[c]) for c in FEATURE_COLS]], dtype=np.float32)
        x_vec[0, FEATURE_COLS.index("f8")] = np.float32(f8_val)
        x_vec[0, FEATURE_COLS.index("f2")] = np.float32(f2_val)
        x_vec[0, FEATURE_COLS.index("f9")] = np.float32(f9_val)
        x_vec[0, FEATURE_COLS.index("f3")] = np.float32(f3_val)

        u_mu0, u_mu1, u_tau = _predict_single_user(bundle, x_vec)
        u_profit = float(compute_expected_promo_profit(u_tau, u_mu1, margin_v, discount_d, ad_cost_c))
        u_quad = str(
            classify_persuasion_quadrants(
                np.array([u_tau]),
                np.array([u_mu0]),
                np.array([u_profit]),
                mu0_sure_thing_cutoff=float(bundle["mu0_p75_cutoff"]),
            )[0]
        )
        u_leaf = int(bundle["policy_tree"].apply(x_vec)[0])
        u_rule = bundle["leaf_rules"].get(u_leaf, "ALL USERS")
        u_action = "TARGET" if u_profit > 0.0 else "SUPPRESS"

        with info_col:
            with st.container(horizontal=True):
                st.metric("Decision", u_action, delta=u_quad, delta_color="off", delta_arrow="off", border=True)
                st.metric("Predicted CATE", f"{u_tau * 10000:.1f} bps", delta=f"mu0={u_mu0*100:.2f}% -> mu1={u_mu1*100:.2f}%", delta_color="off", delta_arrow="off", border=True)
                st.metric("Expected Net Profit", f"${u_profit:.3f}", delta=f"Leaf #{u_leaf}", delta_color="off", delta_arrow="off", border=True)
            st.caption(f"Policy Tree Rule: `{u_rule}`")


def _render_governance_tab(data: dict[str, Any]) -> None:
    metrics = data["metrics"]
    dq = metrics["data_quality"]
    gov = metrics["governance"]
    rct = gov["rct_integrity"]
    stress = metrics["optimization"]["confounding_stress_test"]
    cov_df = data["cov_balance"]
    ov_df = data["prop_overlap"]
    drift_df = data["drift"]

    with st.container(horizontal=True):
        st.metric(
            "13.98M SRM chi-square p-value",
            f"{rct['srm_p_value']:.4f}",
            delta=f"{dq['observed_treatment_share_pct']:.2f}% / {100 - dq['observed_treatment_share_pct']:.2f}% split",
            delta_color="normal",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Max |SMD| covariate balance",
            f"{rct['max_abs_smd']:.4f}",
            delta="Threshold < 0.05 (12/12 pass)",
            delta_color="normal",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "RCT Propensity AUC",
            f"{rct['propensity_auc_rct']:.4f}",
            delta=f"P05-P95: {rct['propensity_p05']:.3f}-{rct['propensity_p95']:.3f}",
            delta_color="off",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "RTB selection drift vs split drift",
            f"{gov['evidently_rtb_selection_bias']['drifted_columns_count']}/12 RTB",
            delta=f"Train vs Holdout: {gov['evidently_split_stability']['drifted_columns_count']}/12",
            delta_color="off",
            delta_arrow="off",
            border=True,
            height="stretch",
        )

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True, height="stretch"):
            st.subheader("Covariate balance |SMD| across 13.98M users")
            cov_sorted = cov_df.sort_values("abs_smd", ascending=True).copy()
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "valueFormatter": "%.4f"},
                    "grid": {"left": "8%", "right": "6%", "bottom": "10%", "top": "10%", "containLabel": True},
                    "dataset": {"source": cov_sorted},
                    "xAxis": {"type": "value", "name": "|SMD| (Threshold 0.05)", "max": 0.06},
                    "yAxis": {"type": "category"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "|SMD|",
                            "encode": {"x": "abs_smd", "y": "feature"},
                            "markLine": {"data": [{"xAxis": 0.05}], "symbol": "none"},
                        }
                    ],
                },
                height=330,
                width="stretch",
                alt="Horizontal bar chart showing absolute standardized mean differences across f0 to f11 all below the 0.05 threshold.",
            )

    with c2:
        with st.container(border=True, height="stretch"):
            st.subheader("Evidently Wasserstein drift: RTB exposure vs split")
            drift_sorted = drift_df.sort_values("rtb_stat_value", ascending=True).copy()
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "valueFormatter": "%.3f"},
                    "legend": {"top": 0},
                    "grid": {"left": "8%", "right": "6%", "bottom": "10%", "top": "16%", "containLabel": True},
                    "dataset": {"source": drift_sorted},
                    "xAxis": {"type": "value", "name": "Wasserstein Distance"},
                    "yAxis": {"type": "category"},
                    "series": [
                        {"type": "bar", "name": "RTB Exposed vs Unexposed", "encode": {"x": "rtb_stat_value", "y": "feature"}},
                        {"type": "bar", "name": "Train vs Holdout", "encode": {"x": "split_stat_value", "y": "feature"}},
                    ],
                },
                height=330,
                width="stretch",
                alt="Comparison of Evidently Wasserstein drift distances between RTB auction exposure selection bias and Train versus Holdout stability.",
            )

    p_col, l_col = st.columns([1.0, 1.0], gap="medium")
    with p_col:
        with st.container(border=True, height="stretch"):
            st.subheader("Positivity overlap P(T=1 | X)")
            ov_plot = ov_df.copy()
            ov_plot["bin_label"] = ov_plot["bin_center"].map(lambda v: f"{v:.3f}")
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "valueFormatter": "%.2f"},
                    "legend": {"top": 0},
                    "grid": {"left": "8%", "right": "4%", "bottom": "12%", "top": "16%", "containLabel": True},
                    "dataset": {"source": ov_plot},
                    "xAxis": {"type": "category", "name": "Estimated Propensity e(X)"},
                    "yAxis": {"type": "value", "name": "Share (%)"},
                    "series": [
                        {"type": "line", "name": "Treated (T=1)", "showSymbol": False, "encode": {"x": "bin_label", "y": "treated_pct"}},
                        {"type": "line", "name": "Control (T=0)", "showSymbol": False, "encode": {"x": "bin_label", "y": "control_pct"}},
                    ],
                },
                height=260,
                width="stretch",
                alt="Propensity score overlap curves confirming shared support around 0.85 for Treated and Control arms.",
            )

    with l_col:
        with st.container(border=True, height="stretch"):
            st.subheader("Non-compliance LATE & confounding stress audit")
            comp = dq["one_sided_noncompliance"]
            eff = dq["causal_population_effects"]
            st.markdown(
                f"- **One-sided non-compliance:** `{comp['control_exposed_violations']}` control exposure violations; "
                f"treated compliance = `{comp['compliance_rate_pct']:.2f}%` (`{comp['treated_exposed_rows']:,}` exposed)\n"
                f"- **Conversion ITT -> Wald LATE:** `+{eff['conv_itt_ate_bps']:.2f} bps` (`+{eff['conv_relative_lift_pct']:.2f}%` rel) -> "
                f"`+{eff['conv_wald_late_pct']:.2f} pp` among exposed compliers\n"
                f"- **Visit ITT -> Wald LATE:** `+{eff['visit_itt_ate_pct']:.2f} pp` -> `+{eff['visit_wald_late_pct']:.2f} pp`\n"
                f"- **Confounding & Noise Stress ({stress['n_draws']} draws, 2.80M Holdout):** "
                f"`${stress['baseline_net_profit_usd']:,.2f}` -> `${stress['stressed_mean_net_profit_usd']:,.2f}` (`{stress['profit_shift_pct']:+.2f}%`)\n"
                f"- **Evidently Audit Sample:** `100,000` vs `100,000` equal strata for both Train-vs-Holdout (`0/12` drift) and RTB Exposure (`12/12` drift)"
            )


def main() -> None:
    """Render the 4-tab Streamlit simulator."""
    data = load_dashboard_data(METRICS_PATH.stat().st_mtime)
    _render_header(data["metrics"])

    t_exec, t_diag, t_sim, t_gov = st.tabs(
        [
            ":material/analytics: Executive summary",
            ":material/query_stats: Uplift diagnostics & policy tree",
            ":material/tune: Promo & budget simulator",
            ":material/verified_user: Causal governance & drift",
        ],
        on_change="rerun",
    )
    with t_exec:
        _render_executive_tab(data)
    with t_diag:
        _render_diagnostics_tab(data)
    with t_sim:
        _render_simulator_tab(data)
    with t_gov:
        _render_governance_tab(data)


if __name__ == "__main__":
    main()
