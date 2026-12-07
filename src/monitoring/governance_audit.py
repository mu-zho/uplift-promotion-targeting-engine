"""3-Layer Causal Governance: RCT Integrity, Positivity Overlap, and Evidently Selection-Bias Drift."""

from __future__ import annotations

import gc
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.features.build_dataset import FEATURE_COLS
from src.utils.config import load_config, load_json_file, resolve_path, update_metrics_summary


def _extract_evidently_drifts(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    html_out_path: str | None = None,
) -> dict[str, Any]:
    """Run Evidently DataDriftPreset and extract structured per-column drift statistics."""
    report = Report(metrics=[DataDriftPreset()])
    snapshot = report.run(reference_data=ref_df, current_data=cur_df)
    if html_out_path is not None:
        out_p = resolve_path(html_out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        snapshot.save_html(str(out_p))

    snap_dict = snapshot.dict()
    drifted_count = 0
    drift_share = 0.0
    columns: list[dict[str, Any]] = []

    for m in snap_dict.get("metrics", []):
        m_cfg = m.get("config", {})
        m_type = str(m_cfg.get("type", ""))
        if "DriftedColumnsCount" in m_type:
            val = m.get("value", {})
            drifted_count = int(round(float(val.get("count", 0))))
            drift_share = round(float(val.get("share", 0.0)), 4)
        elif "ValueDrift" in m_type:
            col = str(m_cfg.get("column", ""))
            method = str(m_cfg.get("method", ""))
            thresh = float(m_cfg.get("threshold", 0.1))
            stat_val = float(m.get("value", 0.0))
            is_p_val = "p_value" in method.lower()
            is_drifted = (stat_val < thresh) if is_p_val else (stat_val >= thresh)
            columns.append(
                {
                    "column": col,
                    "method": method,
                    "threshold": thresh,
                    "stat_value": round(stat_val, 5),
                    "drifted": bool(is_drifted),
                    "ref_mean": round(float(ref_df[col].mean()), 4),
                    "cur_mean": round(float(cur_df[col].mean()), 4),
                }
            )

    columns.sort(
        key=lambda r: (
            not r["drifted"],
            -r["stat_value"] if "p_value" not in r["method"].lower() else r["stat_value"],
        )
    )
    return {
        "reference_rows": int(len(ref_df)),
        "current_rows": int(len(cur_df)),
        "monitored_columns": len(ref_df.columns),
        "drifted_columns_count": drifted_count,
        "drift_share_pct": round(drift_share * 100.0, 2),
        "columns": columns,
    }


def run_governance_audit(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run Positivity overlap check + Evidently Split Stability & RTB Selection-Bias drift audit."""
    cfg = cfg or load_config()
    data_cfg = cfg["data"]
    gov_cfg = cfg["governance"]
    app_data_dir = resolve_path(cfg["paths"]["app_data_dir"])
    app_data_dir.mkdir(parents=True, exist_ok=True)

    dq_audit = load_json_file(cfg["paths"]["data_quality_audit_path"])
    full_pq = resolve_path(data_cfg["full_parquet_path"])
    train_pq = resolve_path(data_cfg["train_parquet_path"])
    hold_pq = resolve_path(data_cfg["holdout_parquet_path"])
    sample_n = int(gov_cfg["evidently_sample_rows"])
    feat_sql = ", ".join(FEATURE_COLS)

    con = duckdb.connect(database=":memory:")
    try:
        con.execute(f"SET memory_limit='{data_cfg['duckdb_memory_limit']}';")
        con.execute(f"SET threads={int(data_cfg['duckdb_threads'])};")

        # 1. Positivity / Propensity Overlap model: fit LogisticRegression on 300k Train, eval on 200k Holdout
        tr_prop_df = con.execute(
            f"SELECT {feat_sql}, treatment FROM read_parquet('{train_pq.as_posix()}') USING SAMPLE 300000 ROWS (reservoir, 42)"
        ).df()
        ho_prop_df = con.execute(
            f"SELECT {feat_sql}, treatment FROM read_parquet('{hold_pq.as_posix()}') USING SAMPLE 200000 ROWS (reservoir, 99)"
        ).df()

        # 2. Split Stability sample: Train vs Holdout (100k each)
        ref_split_df = tr_prop_df[FEATURE_COLS].iloc[:sample_n].copy()
        cur_split_df = ho_prop_df[FEATURE_COLS].iloc[:sample_n].copy()

        # 3. RTB Selection-Bias sample: filter FIRST in subquery, then sample exact 100k per arm
        exp_df = con.execute(
            f"""
            SELECT * FROM (
                SELECT {feat_sql}
                FROM read_parquet('{full_pq.as_posix()}')
                WHERE treatment = 1 AND exposure = 1
            )
            USING SAMPLE {sample_n} ROWS (reservoir, 17)
            """
        ).df()
        unexp_df = con.execute(
            f"""
            SELECT * FROM (
                SELECT {feat_sql}
                FROM read_parquet('{full_pq.as_posix()}')
                WHERE treatment = 1 AND exposure = 0
            )
            USING SAMPLE {sample_n} ROWS (reservoir, 19)
            """
        ).df()
    finally:
        con.close()

    # Fit Positivity Check
    scaler = StandardScaler()
    x_tr_s = scaler.fit_transform(tr_prop_df[FEATURE_COLS].to_numpy(dtype=np.float64))
    x_ho_s = scaler.transform(ho_prop_df[FEATURE_COLS].to_numpy(dtype=np.float64))
    clf = LogisticRegression(C=1.0, max_iter=300, random_state=42)
    clf.fit(x_tr_s, tr_prop_df["treatment"].to_numpy(dtype=np.int8))
    e_hat_hold = clf.predict_proba(x_ho_s)[:, 1]
    t_ho = ho_prop_df["treatment"].to_numpy(dtype=np.int8)
    propensity_auc = float(roc_auc_score(t_ho, e_hat_hold))

    # Build 20-bin overlap histogram around [0.75, 0.95] (or full [min, max])
    bin_edges = np.linspace(0.75, 0.95, 21)
    h1, _ = np.histogram(e_hat_hold[t_ho == 1], bins=bin_edges, density=False)
    h0, _ = np.histogram(e_hat_hold[t_ho == 0], bins=bin_edges, density=False)
    h1_pct = h1 / max(1, int(np.sum(t_ho == 1))) * 100.0
    h0_pct = h0 / max(1, int(np.sum(t_ho == 0))) * 100.0
    overlap_df = pd.DataFrame(
        {
            "bin_center": np.round(0.5 * (bin_edges[:-1] + bin_edges[1:]), 4),
            "treated_pct": np.round(h1_pct, 3),
            "control_pct": np.round(h0_pct, 3),
        }
    )
    overlap_df.to_parquet(app_data_dir / "propensity_overlap.parquet", index=False)

    # Save covariate balance table from full 13.98M audit
    cov_balance = pd.DataFrame(dq_audit["covariate_balance"]["features"])
    cov_balance.to_parquet(app_data_dir / "covariate_balance.parquet", index=False)

    del tr_prop_df, ho_prop_df, x_tr_s, x_ho_s
    gc.collect()

    # Evidently AI Drift Runs
    print("[governance] Running Evidently Split Stability (Train vs Holdout) ...")
    split_drift = _extract_evidently_drifts(ref_split_df, cur_split_df)

    print("[governance] Running Evidently RTB Selection Bias (Exposed vs Unexposed Treated) ...")
    rtb_drift = _extract_evidently_drifts(
        unexp_df,
        exp_df,
        html_out_path="reports/evidently_rtb_selection_drift.html",
    )

    # Combine drift comparison into compact Parquet for dashboard & charts
    split_map = {c["column"]: c for c in split_drift["columns"]}
    rtb_rows = []
    for c in rtb_drift["columns"]:
        col = c["column"]
        sp = split_map.get(col, {})
        rtb_rows.append(
            {
                "feature": col,
                "split_stat_value": sp.get("stat_value", 0.0),
                "split_drifted": bool(sp.get("drifted", False)),
                "rtb_stat_value": c["stat_value"],
                "rtb_drifted": bool(c["drifted"]),
                "method": c["method"],
                "unexposed_mean": c["ref_mean"],
                "exposed_mean": c["cur_mean"],
            }
        )
    pd.DataFrame(rtb_rows).to_parquet(app_data_dir / "drift_comparison.parquet", index=False)

    gov_payload = {
        "rct_integrity": {
            "total_rows": dq_audit["total_rows"],
            "srm_chi2_stat": dq_audit["srm_chi2_stat"],
            "srm_p_value": dq_audit["srm_p_value"],
            "srm_passed": dq_audit["srm_passed"],
            "max_abs_smd": dq_audit["covariate_balance"]["max_abs_smd"],
            "all_covariates_balanced": dq_audit["covariate_balance"]["all_balanced"],
            "propensity_auc_rct": round(propensity_auc, 5),
            "propensity_p05": round(float(np.quantile(e_hat_hold, 0.05)), 5),
            "propensity_p95": round(float(np.quantile(e_hat_hold, 0.95)), 5),
        },
        "evidently_split_stability": split_drift,
        "evidently_rtb_selection_bias": rtb_drift,
    }
    update_metrics_summary("governance", gov_payload)
    print(
        f"[governance] Propensity AUC={propensity_auc:.4f} | "
        f"Split Drift={split_drift['drifted_columns_count']}/{split_drift['monitored_columns']} | "
        f"RTB Selection Drift={rtb_drift['drifted_columns_count']}/{rtb_drift['monitored_columns']}"
    )
    return gov_payload


def main() -> None:
    run_governance_audit()


if __name__ == "__main__":
    main()
