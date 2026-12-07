"""Generate 6 crisp 300-DPI GitHub Light single-panel PNG figures from metrics_summary.json."""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.config import load_config, load_metrics_summary, resolve_path

matplotlib.use("Agg")

BG_WHITE = "#FFFFFF"
TEXT_PRIMARY = "#1F2328"
TEXT_MUTED = "#57606A"
GRID_GRAY = "#D0D7DE"
ACCENT_BLUE = "#0969DA"
ACCENT_GREEN = "#1A7F37"
ACCENT_ORANGE = "#BC4C00"
ACCENT_RED = "#CF222E"
ACCENT_PURPLE = "#8250DF"
NEUTRAL_GRAY = "#6E7781"


def _apply_github_light_style(ax: plt.Axes) -> None:
    ax.set_facecolor(BG_WHITE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID_GRAY)
    ax.spines["bottom"].set_color(GRID_GRAY)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9.5)
    ax.grid(axis="y", color=GRID_GRAY, linestyle="--", linewidth=0.6, alpha=0.6)


def build_all_figures() -> list[str]:
    """Render all 6 single-panel PNG figures into reports/figures/."""
    cfg = load_config()
    metrics = load_metrics_summary()
    app_dir = resolve_path(cfg["paths"]["app_data_dir"])
    fig_dir = resolve_path(cfg["paths"]["figures_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)

    qini_df = pd.read_parquet(app_dir / "qini_curves.parquet")
    shap_df = pd.read_parquet(app_dir / "global_shap_cate.parquet")
    cov_df = pd.read_parquet(app_dir / "covariate_balance.parquet")
    drift_df = pd.read_parquet(app_dir / "drift_comparison.parquet")

    saved_paths: list[str] = []

    # 1. Holdout IPW Qini Curves
    fig, ax = plt.subplots(figsize=(8.0, 4.7), dpi=300, facecolor=BG_WHITE)
    _apply_github_light_style(ax)
    conv_q = qini_df[qini_df["target"] == "conversion"]
    hold_bench = metrics["modeling"]["holdout_benchmark"]
    winner = metrics["modeling"]["winner_model"]

    palette = {
        "R-Learner": "#0550AE",
        "DR-Learner": ACCENT_BLUE,
        "X-Learner": ACCENT_GREEN,
        "T-Learner": ACCENT_PURPLE,
        "S-Learner": ACCENT_ORANGE,
        "Propensity Baseline": ACCENT_RED,
    }
    first_model = conv_q["model"].iloc[0]
    rand_sub = conv_q[conv_q["model"] == first_model]
    ax.plot(
        rand_sub["audience_pct"],
        rand_sub["random_inc_per_1k"],
        linestyle="--",
        color=NEUTRAL_GRAY,
        linewidth=1.5,
        label="Random Targeting (0.000/1k gain)",
    )
    for m_name in ["R-Learner", "DR-Learner", "X-Learner", "T-Learner", "S-Learner", "Propensity Baseline"]:
        sub = conv_q[conv_q["model"] == m_name]
        if sub.empty:
            continue
        q_gain = hold_bench[m_name]["qini_gain_per_1k"]
        lw = 2.6 if m_name == winner else 1.7
        tag = f"{m_name} ({'+' if q_gain >= 0 else ''}{q_gain:.3f}/1k)"
        if m_name == winner:
            tag += " [Winner]"
        ax.plot(sub["audience_pct"], sub["model_inc_per_1k"], color=palette[m_name], linewidth=lw, label=tag)

    ax.set_title(
        "Holdout IPW Qini Curves: Incremental Conversions per 1,000 Users",
        fontsize=12.0,
        fontweight="bold",
        color=TEXT_PRIMARY,
        loc="left",
        pad=12,
    )
    ax.set_xlabel("Targeted Audience Share (%)", fontsize=10, color=TEXT_MUTED)
    ax.set_ylabel("Cumulative Incremental Conversions / 1,000 Users", fontsize=10, color=TEXT_MUTED)
    ax.legend(frameon=True, facecolor=BG_WHITE, edgecolor=GRID_GRAY, fontsize=8.5, loc="lower right")
    p1 = fig_dir / "qini_uplift_curves.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    saved_paths.append(str(p1))

    # 2. Policy Net Incremental Profit Comparison
    fig, ax = plt.subplots(figsize=(8.0, 4.7), dpi=300, facecolor=BG_WHITE)
    _apply_github_light_style(ax)
    policies = metrics["optimization"]["holdout_policies"]
    order_names = [
        "Blanket Targeting (100%)",
        "Propensity Top-20%",
        "Naive Uplift-Only (Ignore D)",
        "Distilled Policy Tree",
        "Cannibalization-Aware Optimizer",
    ]
    labels = ["Blanket\n(100%)", "Propensity\nTop-20%", "Naive Uplift\n(Ignore D)", "Policy\nTree", "Causal\nOptimizer"]
    profits = [policies[k]["realized_net_profit_usd"] / 1000.0 for k in order_names]
    errors = [1.96 * policies[k]["profit_se_usd"] / 1000.0 for k in order_names]
    colors = [NEUTRAL_GRAY, ACCENT_RED, ACCENT_ORANGE, ACCENT_PURPLE, ACCENT_BLUE]

    x_pos = np.arange(len(labels))
    bars = ax.bar(
        x_pos,
        profits,
        yerr=errors,
        capsize=4,
        color=colors,
        width=0.56,
        edgecolor="none",
        error_kw={"ecolor": TEXT_PRIMARY, "lw": 1.1},
    )
    ax.axhline(0.0, color=TEXT_PRIMARY, linewidth=0.9)
    for bar, val, err in zip(bars, profits, errors, strict=True):
        label_str = f"${val:,.1f}k" if val >= 0 else f"-${abs(val):,.1f}k"
        y_txt = (val + err + 4.5) if val >= 0 else (val - err - 5.5)
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            y_txt,
            label_str,
            ha="center",
            va="bottom" if val >= 0 else "top",
            fontsize=9,
            fontweight="bold",
            color=TEXT_PRIMARY,
        )
    ax.set_ylim(
        min(p - e for p, e in zip(profits, errors, strict=True)) - 22.0,
        max(p + e for p, e in zip(profits, errors, strict=True)) + 22.0,
    )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=9.2, color=TEXT_PRIMARY)
    ax.set_ylabel("Holdout Realized IPW Net Profit ($ Thousands)", fontsize=10, color=TEXT_MUTED)
    ax.set_title(
        "Holdout Policy Comparison: Net Incremental Profit (with 95% CI)",
        fontsize=12.0,
        fontweight="bold",
        color=TEXT_PRIMARY,
        loc="left",
        pad=12,
    )
    p2 = fig_dir / "profit_policy_comparison.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=300)
    plt.close(fig)
    saved_paths.append(str(p2))

    # 3. Single-Panel TreeSHAP CATE Drivers
    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=300, facecolor=BG_WHITE)
    _apply_github_light_style(ax)
    top_shap = shap_df.head(8).iloc[::-1]
    ax.barh(top_shap["feature"], top_shap["share_pct"], color=ACCENT_BLUE, height=0.62)
    for i, (_, row) in enumerate(top_shap.iterrows()):
        ax.text(row["share_pct"] + 0.6, i, f"{row['share_pct']:.1f}%", va="center", fontsize=9.2, fontweight="bold", color=TEXT_PRIMARY)
    ax.set_xlim(0, float(top_shap["share_pct"].max()) * 1.18)
    ax.set_xlabel("Share of Mean |SHAP| on CATE (%)", fontsize=10, color=TEXT_MUTED)
    ax.set_title("Top TreeSHAP Drivers of Treatment Uplift", fontsize=12.0, fontweight="bold", color=TEXT_PRIMARY, loc="left", pad=12)
    ax.grid(axis="x", color=GRID_GRAY, linestyle="--", linewidth=0.6, alpha=0.6)
    ax.grid(axis="y", visible=False)
    p3 = fig_dir / "shap_cate_drivers.png"
    fig.tight_layout()
    fig.savefig(p3, dpi=300)
    plt.close(fig)
    saved_paths.append(str(p3))

    # 4. Single-Panel 4-Quadrant Persuasion Economics
    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=300, facecolor=BG_WHITE)
    _apply_github_light_style(ax)
    quad_rows = metrics["optimization"]["quadrant_breakdown"]
    q_names = [q["quadrant"] for q in quad_rows]
    q_profits = [q["if_targeted_ipw_profit_usd"] / 1000.0 for q in quad_rows]
    q_shares = [q["audience_share_pct"] for q in quad_rows]
    q_colors = [ACCENT_GREEN, ACCENT_ORANGE, NEUTRAL_GRAY, ACCENT_RED]
    yq = np.arange(len(q_names))
    ax.barh(yq, q_profits, color=q_colors, height=0.54)
    ax.axvline(0.0, color=TEXT_PRIMARY, linewidth=0.9)
    for i, (prof, sh) in enumerate(zip(q_profits, q_shares, strict=True)):
        prof_str = f"${prof:,.1f}k" if prof >= 0 else f"-${abs(prof):,.1f}k"
        x_txt = (prof + 3.5) if prof >= 0 else 3.5
        ax.text(
            x_txt,
            i,
            f"{prof_str} ({sh:.1f}% pop)",
            va="center",
            ha="left",
            fontsize=9.2,
            fontweight="bold",
            color=TEXT_PRIMARY,
        )
    ax.set_yticks(yq)
    ax.set_yticklabels(q_names, fontsize=9.8, color=TEXT_PRIMARY)
    ax.set_xlim(min(q_profits) - 20.0, max(q_profits) + 88.0)
    ax.set_xlabel("Holdout IPW Net Profit If Targeted ($ Thousands)", fontsize=10, color=TEXT_MUTED)
    ax.set_title("4-Quadrant Persuasion Economics (2.80M Holdout)", fontsize=12.0, fontweight="bold", color=TEXT_PRIMARY, loc="left", pad=12)
    ax.grid(axis="x", color=GRID_GRAY, linestyle="--", linewidth=0.6, alpha=0.6)
    ax.grid(axis="y", visible=False)
    p4 = fig_dir / "persuasion_quadrants.png"
    fig.tight_layout()
    fig.savefig(p4, dpi=300)
    plt.close(fig)
    saved_paths.append(str(p4))

    # 5. Single-Panel Full 13.98M RCT Covariate Balance
    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=300, facecolor=BG_WHITE)
    _apply_github_light_style(ax)
    cov_sorted = cov_df.sort_values("abs_smd", ascending=True)
    ax.barh(cov_sorted["feature"], cov_sorted["abs_smd"], color=ACCENT_GREEN, height=0.62)
    ax.axvline(0.05, color=ACCENT_RED, linestyle="--", linewidth=1.4, label="0.05 Balance Threshold")
    ax.set_xlim(0, max(0.06, float(cov_sorted["abs_smd"].max()) * 1.25))
    ax.set_xlabel("Absolute Standardized Mean Difference |SMD|", fontsize=10, color=TEXT_MUTED)
    ax.set_title("Full 13.98M RCT Covariate Balance (T=1 vs T=0)", fontsize=12.0, fontweight="bold", color=TEXT_PRIMARY, loc="left", pad=12)
    ax.legend(frameon=True, facecolor=BG_WHITE, edgecolor=GRID_GRAY, fontsize=8.8, loc="lower right")
    ax.grid(axis="x", color=GRID_GRAY, linestyle="--", linewidth=0.6, alpha=0.6)
    ax.grid(axis="y", visible=False)
    p5 = fig_dir / "rct_covariate_balance.png"
    fig.tight_layout()
    fig.savefig(p5, dpi=300)
    plt.close(fig)
    saved_paths.append(str(p5))

    # 6. Single-Panel Evidently RTB Selection Bias vs Split Stability
    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=300, facecolor=BG_WHITE)
    _apply_github_light_style(ax)
    drift_sorted = drift_df.sort_values("rtb_stat_value", ascending=True)
    y_d = np.arange(len(drift_sorted))
    ax.barh(y_d + 0.18, drift_sorted["rtb_stat_value"], height=0.35, color=ACCENT_RED, label="RTB Exposed vs Unexposed (T=1)")
    ax.barh(y_d - 0.18, drift_sorted["split_stat_value"], height=0.35, color=ACCENT_BLUE, label="Train vs Holdout Split Stability")
    ax.axvline(0.10, color=TEXT_PRIMARY, linestyle="--", linewidth=1.2, label="0.10 Drift Threshold")
    ax.set_yticks(y_d)
    ax.set_yticklabels(drift_sorted["feature"], fontsize=9.2, color=TEXT_PRIMARY)
    ax.set_xlabel("Evidently Wasserstein Drift Distance", fontsize=10, color=TEXT_MUTED)
    ax.set_title("Selection Bias vs Split Stability (Evidently AI)", fontsize=12.0, fontweight="bold", color=TEXT_PRIMARY, loc="left", pad=12)
    ax.legend(frameon=True, facecolor=BG_WHITE, edgecolor=GRID_GRAY, fontsize=8.5, loc="lower right")
    ax.grid(axis="x", color=GRID_GRAY, linestyle="--", linewidth=0.6, alpha=0.6)
    ax.grid(axis="y", visible=False)
    p6 = fig_dir / "evidently_selection_drift.png"
    fig.tight_layout()
    fig.savefig(p6, dpi=300)
    plt.close(fig)
    saved_paths.append(str(p6))

    print(f"[figures] Generated {len(saved_paths)} single-panel charts in {fig_dir}")
    return saved_paths


def main() -> None:
    build_all_figures()


if __name__ == "__main__":
    main()
