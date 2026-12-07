"""Pandera schema contract + full 13.98M DuckDB RCT integrity & causal reconciliation audit."""

from __future__ import annotations

from typing import Any

import duckdb
import numpy as np
import pandas as pd
from pandera.pandas import Check, Column, DataFrameSchema
from scipy import stats

from src.utils.config import (
    load_config,
    resolve_path,
    update_metrics_summary,
    write_json_atomic,
)

FEATURE_COLS = [f"f{i}" for i in range(12)]
BINARY_COLS = ["treatment", "conversion", "visit", "exposure"]


def build_criteo_schema() -> DataFrameSchema:
    """Construct Pandera schema contract for Criteo Uplift v2.1 records."""
    columns: dict[str, Column] = {
        "row_id": Column(int, checks=Check.ge(1), nullable=False, coerce=True),
        "split_id": Column(int, checks=Check.isin([0, 1, 2]), nullable=False, coerce=True),
    }
    for col in FEATURE_COLS:
        columns[col] = Column(
            float,
            checks=Check(lambda s: np.isfinite(s).all(), error=f"{col} contains non-finite values"),
            nullable=False,
            coerce=True,
        )
    for col in BINARY_COLS:
        columns[col] = Column(int, checks=Check.isin([0, 1]), nullable=False, coerce=True)
    return DataFrameSchema(columns, strict=True)


def validate_dataframe_contract(df: pd.DataFrame) -> pd.DataFrame:
    """Validate a DataFrame against the strict Criteo Uplift Pandera contract."""
    schema = build_criteo_schema()
    return schema.validate(df, lazy=True)


def run_full_rct_audit(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Audit 100% of the 13.98M Criteo Parquet via DuckDB and Pandera."""
    cfg = cfg or load_config()
    data_cfg = cfg["data"]
    gov_cfg = cfg["governance"]
    parquet_path = resolve_path(data_cfg["full_parquet_path"])
    if not parquet_path.exists():
        raise FileNotFoundError(f"Full Parquet not found at {parquet_path}. Run ingest first.")

    pq_sql = parquet_path.as_posix()
    con = duckdb.connect(database=":memory:")
    try:
        con.execute(f"SET memory_limit='{data_cfg['duckdb_memory_limit']}';")
        con.execute(f"SET threads={int(data_cfg['duckdb_threads'])};")

        # Validate sample schema with Pandera.
        sample_n = int(data_cfg["pandera_sample_rows"])
        sample_df = con.execute(
            f"SELECT * FROM read_parquet('{pq_sql}') USING SAMPLE {sample_n} ROWS (reservoir, 42)"
        ).df()
        validate_dataframe_contract(sample_df)

        # Compute exact full-population null, SRM, compliance, and ITT/LATE metrics.
        null_exprs = ", ".join(
            f"SUM(CASE WHEN {c} IS NULL THEN 1 ELSE 0 END) AS null_{c}"
            for c in ["row_id", "split_id", *FEATURE_COLS, *BINARY_COLS]
        )
        summary_sql = f"""
        SELECT
            COUNT(*) AS total_rows,
            SUM(CASE WHEN treatment = 1 THEN 1 ELSE 0 END) AS treated_rows,
            SUM(CASE WHEN treatment = 0 THEN 1 ELSE 0 END) AS control_rows,
            SUM(CASE WHEN treatment = 0 AND exposure = 1 THEN 1 ELSE 0 END) AS control_exposed_violations,
            SUM(CASE WHEN treatment = 1 AND exposure = 1 THEN 1 ELSE 0 END) AS treated_exposed_rows,
            AVG(CASE WHEN treatment = 1 THEN CAST(conversion AS DOUBLE) END) AS conv_rate_treated,
            AVG(CASE WHEN treatment = 0 THEN CAST(conversion AS DOUBLE) END) AS conv_rate_control,
            AVG(CASE WHEN treatment = 1 THEN CAST(visit AS DOUBLE) END) AS visit_rate_treated,
            AVG(CASE WHEN treatment = 0 THEN CAST(visit AS DOUBLE) END) AS visit_rate_control,
            AVG(CASE WHEN treatment = 1 AND visit = 1 THEN CAST(conversion AS DOUBLE) END) AS conv_given_visit_treated,
            AVG(CASE WHEN treatment = 0 AND visit = 1 THEN CAST(conversion AS DOUBLE) END) AS conv_given_visit_control,
            AVG(CAST(conversion AS DOUBLE)) AS overall_conv_rate,
            AVG(CAST(visit AS DOUBLE)) AS overall_visit_rate,
            AVG(CAST(exposure AS DOUBLE)) AS overall_exposure_rate,
            {null_exprs}
        FROM read_parquet('{pq_sql}')
        """
        row = con.execute(summary_sql).fetchdf().iloc[0].to_dict()

        total_rows = int(row["total_rows"])
        treated_rows = int(row["treated_rows"])
        control_rows = int(row["control_rows"])
        null_count = sum(int(row[f"null_{c}"]) for c in ["row_id", "split_id", *FEATURE_COLS, *BINARY_COLS])
        control_violations = int(row["control_exposed_violations"])
        treated_exposed_rows = int(row["treated_exposed_rows"])

        if null_count != 0:
            raise ValueError(f"Detected {null_count} null values in Criteo Parquet")
        if control_violations != 0:
            raise ValueError(f"One-sided non-compliance violated: {control_violations} control rows exposed")

        expected_t_share = float(gov_cfg["expected_treatment_share"])
        chi2_stat, srm_p_value = stats.chisquare(
            f_obs=[treated_rows, control_rows],
            f_exp=[total_rows * expected_t_share, total_rows * (1.0 - expected_t_share)],
        )

        compliance_rate = treated_exposed_rows / treated_rows
        conv_itt = float(row["conv_rate_treated"] - row["conv_rate_control"])
        conv_late = conv_itt / compliance_rate
        visit_itt = float(row["visit_rate_treated"] - row["visit_rate_control"])
        visit_late = visit_itt / compliance_rate

        # Compute exact 13.98M standardized mean differences.
        smd_exprs = ", ".join(
            f"""
            AVG(CASE WHEN treatment = 1 THEN CAST({col} AS DOUBLE) END) AS mean1_{col},
            AVG(CASE WHEN treatment = 0 THEN CAST({col} AS DOUBLE) END) AS mean0_{col},
            VAR_SAMP(CASE WHEN treatment = 1 THEN CAST({col} AS DOUBLE) END) AS var1_{col},
            VAR_SAMP(CASE WHEN treatment = 0 THEN CAST({col} AS DOUBLE) END) AS var0_{col}
            """
            for col in FEATURE_COLS
        )
        smd_row = con.execute(f"SELECT {smd_exprs} FROM read_parquet('{pq_sql}')").fetchdf().iloc[0]
        smd_list = []
        smd_threshold = float(gov_cfg["smd_threshold"])
        for col in FEATURE_COLS:
            m1 = float(smd_row[f"mean1_{col}"])
            m0 = float(smd_row[f"mean0_{col}"])
            v1 = float(smd_row[f"var1_{col}"])
            v0 = float(smd_row[f"var0_{col}"])
            pooled_sd = float(np.sqrt(0.5 * (v1 + v0)))
            smd = (m1 - m0) / pooled_sd if pooled_sd > 0 else 0.0
            smd_list.append(
                {
                    "feature": col,
                    "mean_treated": round(m1, 6),
                    "mean_control": round(m0, 6),
                    "smd": round(smd, 6),
                    "abs_smd": round(abs(smd), 6),
                    "balanced": bool(abs(smd) < smd_threshold),
                }
            )
        max_abs_smd = max(item["abs_smd"] for item in smd_list)

        # Reconcile pool split counts.
        split_df = con.execute(
            f"""
            SELECT
                split_id,
                COUNT(*) AS rows,
                AVG(CAST(treatment AS DOUBLE)) AS treatment_share,
                AVG(CAST(conversion AS DOUBLE)) AS conversion_rate,
                AVG(CAST(visit AS DOUBLE)) AS visit_rate,
                AVG(CAST(exposure AS DOUBLE)) AS exposure_rate
            FROM read_parquet('{pq_sql}')
            GROUP BY split_id
            ORDER BY split_id
            """
        ).df()
        split_names = {0: "train_pool", 1: "val_pool", 2: "holdout_full"}
        split_summary = {}
        for _, srow in split_df.iterrows():
            sid = int(srow["split_id"])
            split_summary[split_names[sid]] = {
                "rows": int(srow["rows"]),
                "treatment_share_pct": round(float(srow["treatment_share"]) * 100.0, 4),
                "conversion_rate_pct": round(float(srow["conversion_rate"]) * 100.0, 4),
                "visit_rate_pct": round(float(srow["visit_rate"]) * 100.0, 4),
                "exposure_rate_pct": round(float(srow["exposure_rate"]) * 100.0, 4),
            }
    finally:
        con.close()

    audit_payload: dict[str, Any] = {
        "dataset": "Criteo Uplift Prediction v2.1",
        "total_rows": total_rows,
        "pandera_sample_rows_validated": sample_n,
        "null_values_total": null_count,
        "treated_rows": treated_rows,
        "control_rows": control_rows,
        "observed_treatment_share_pct": round((treated_rows / total_rows) * 100.0, 4),
        "expected_treatment_share_pct": round(expected_t_share * 100.0, 4),
        "srm_chi2_stat": round(float(chi2_stat), 4),
        "srm_p_value": round(float(srm_p_value), 6),
        "srm_passed": bool(float(srm_p_value) >= float(gov_cfg["srm_alpha"])),
        "one_sided_noncompliance": {
            "control_exposed_violations": control_violations,
            "treated_exposed_rows": treated_exposed_rows,
            "compliance_rate_pct": round(compliance_rate * 100.0, 4),
        },
        "causal_population_effects": {
            "overall_conversion_rate_pct": round(float(row["overall_conv_rate"]) * 100.0, 4),
            "overall_visit_rate_pct": round(float(row["overall_visit_rate"]) * 100.0, 4),
            "overall_exposure_rate_pct": round(float(row["overall_exposure_rate"]) * 100.0, 4),
            "conv_rate_treated_pct": round(float(row["conv_rate_treated"]) * 100.0, 4),
            "conv_rate_control_pct": round(float(row["conv_rate_control"]) * 100.0, 4),
            "conv_itt_ate_pct": round(conv_itt * 100.0, 4),
            "conv_itt_ate_bps": round(conv_itt * 10000.0, 2),
            "conv_relative_lift_pct": round((conv_itt / float(row["conv_rate_control"])) * 100.0, 2),
            "conv_wald_late_pct": round(conv_late * 100.0, 4),
            "visit_rate_treated_pct": round(float(row["visit_rate_treated"]) * 100.0, 4),
            "visit_rate_control_pct": round(float(row["visit_rate_control"]) * 100.0, 4),
            "visit_itt_ate_pct": round(visit_itt * 100.0, 4),
            "visit_relative_lift_pct": round((visit_itt / float(row["visit_rate_control"])) * 100.0, 2),
            "visit_wald_late_pct": round(visit_late * 100.0, 4),
            "conv_given_visit_treated_pct": round(float(row["conv_given_visit_treated"]) * 100.0, 4),
            "conv_given_visit_control_pct": round(float(row["conv_given_visit_control"]) * 100.0, 4),
        },
        "covariate_balance": {
            "smd_threshold": smd_threshold,
            "max_abs_smd": round(max_abs_smd, 6),
            "all_balanced": bool(max_abs_smd < smd_threshold),
            "features": smd_list,
        },
        "pool_splits": split_summary,
    }

    audit_path = resolve_path(cfg["paths"]["data_quality_audit_path"])
    write_json_atomic(audit_path, audit_payload)
    update_metrics_summary("data_quality", audit_payload)
    print(
        f"[validate] Audited {total_rows:,} rows | SRM p={srm_p_value:.4f} | "
        f"Max |SMD|={max_abs_smd:.5f} | Conv ITT=+{conv_itt * 10000:.2f} bps | "
        f"Compliance={compliance_rate * 100:.2f}% | Wald LATE=+{conv_late * 100:.2f} pp"
    )
    return audit_payload


def main() -> None:
    run_full_rct_audit()


if __name__ == "__main__":
    main()
