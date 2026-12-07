"""Build unbiased stratified Train (3M), Val (1M), and full Holdout (~2.80M) Parquet splits."""

from __future__ import annotations

from typing import Any

import duckdb

from src.utils.config import load_config, resolve_path, update_metrics_summary

FEATURE_COLS = [f"f{i}" for i in range(12)]
FORBIDDEN_FEATURES = frozenset({"treatment", "conversion", "visit", "exposure", "row_id", "split_id"})


def assert_clean_feature_matrix(columns: list[str]) -> list[str]:
    """Ensure model inputs contain strictly pre-treatment covariates f0..f11."""
    leaked = FORBIDDEN_FEATURES.intersection(columns)
    if leaked:
        raise ValueError(f"Leakage detected: forbidden columns in feature matrix: {sorted(leaked)}")
    if list(columns) != FEATURE_COLS:
        raise ValueError(f"Feature columns mismatch: expected {FEATURE_COLS}, got {list(columns)}")
    return list(columns)


def _sample_stratified_pool(
    con: duckdb.DuckDBPyConnection,
    full_pq_sql: str,
    split_id: int,
    target_rows: int,
    out_sql: str,
    seed_offset: int,
) -> dict[str, Any]:
    """Deterministically draw an unbiased stratified sample preserving (treatment, conversion) shares."""
    pool_count = int(
        con.execute(
            f"SELECT COUNT(*) FROM read_parquet('{full_pq_sql}') WHERE split_id = {split_id}"
        ).fetchone()[0]
    )
    keep_frac = min(1.0, float(target_rows) / float(pool_count))
    feature_sql = ", ".join(FEATURE_COLS)
    # Deterministic per-(treatment, conversion) stratum ordering by hash(row_id + seed_offset)
    # guarantees exact treatment ratio (85/15) and rare-conversion prevalence without replacement bias.
    query = f"""
    COPY (
        WITH ranked AS (
            SELECT
                row_id,
                split_id,
                {feature_sql},
                treatment,
                conversion,
                visit,
                exposure,
                row_number() OVER (
                    PARTITION BY treatment, conversion
                    ORDER BY hash(row_id + {seed_offset})
                ) AS stratum_rn,
                COUNT(*) OVER (PARTITION BY treatment, conversion) AS stratum_total
            FROM read_parquet('{full_pq_sql}')
            WHERE split_id = {split_id}
        )
        SELECT
            row_id,
            split_id,
            {feature_sql},
            treatment,
            conversion,
            visit,
            exposure
        FROM ranked
        WHERE stratum_rn <= CAST(ROUND(stratum_total * {keep_frac:.10f}) AS BIGINT)
    ) TO '{out_sql}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 250000);
    """
    con.execute(query)

    stats_row = con.execute(
        f"""
        SELECT
            COUNT(*) AS rows,
            AVG(CAST(treatment AS DOUBLE)) AS t_share,
            AVG(CAST(conversion AS DOUBLE)) AS conv_rate,
            AVG(CAST(visit AS DOUBLE)) AS visit_rate,
            AVG(CAST(exposure AS DOUBLE)) AS exp_rate
        FROM read_parquet('{out_sql}')
        """
    ).fetchdf().iloc[0]

    return {
        "pool_rows": pool_count,
        "materialized_rows": int(stats_row["rows"]),
        "treatment_share_pct": round(float(stats_row["t_share"]) * 100.0, 4),
        "conversion_rate_pct": round(float(stats_row["conv_rate"]) * 100.0, 4),
        "visit_rate_pct": round(float(stats_row["visit_rate"]) * 100.0, 4),
        "exposure_rate_pct": round(float(stats_row["exp_rate"]) * 100.0, 4),
    }


def build_stratified_splits(cfg: dict[str, Any] | None = None, force: bool = False) -> dict[str, Any]:
    """Create train_3m.parquet, val_1m.parquet, and holdout_full.parquet with zero row_id overlap."""
    cfg = cfg or load_config()
    data_cfg = cfg["data"]
    full_pq = resolve_path(data_cfg["full_parquet_path"])
    train_pq = resolve_path(data_cfg["train_parquet_path"])
    val_pq = resolve_path(data_cfg["val_parquet_path"])
    holdout_pq = resolve_path(data_cfg["holdout_parquet_path"])

    for p in (train_pq, val_pq, holdout_pq):
        p.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(database=":memory:")
    try:
        con.execute(f"SET memory_limit='{data_cfg['duckdb_memory_limit']}';")
        con.execute(f"SET threads={int(data_cfg['duckdb_threads'])};")
        con.execute("SET preserve_insertion_order=false;")

        full_sql = full_pq.as_posix()
        train_sql = train_pq.as_posix()
        val_sql = val_pq.as_posix()
        holdout_sql = holdout_pq.as_posix()

        if force or not train_pq.exists():
            print("[dataset] Building unbiased stratified Train (3.0M) ...")
            train_stats = _sample_stratified_pool(
                con, full_sql, split_id=0, target_rows=int(data_cfg["train_sample_rows"]),
                out_sql=train_sql, seed_offset=101,
            )
        else:
            row = con.execute(
                f"SELECT COUNT(*) AS rows, AVG(CAST(treatment AS DOUBLE)) AS t, AVG(CAST(conversion AS DOUBLE)) AS c, "
                f"AVG(CAST(visit AS DOUBLE)) AS v, AVG(CAST(exposure AS DOUBLE)) AS e FROM read_parquet('{train_sql}')"
            ).fetchdf().iloc[0]
            train_stats = {
                "pool_rows": None,
                "materialized_rows": int(row["rows"]),
                "treatment_share_pct": round(float(row["t"]) * 100.0, 4),
                "conversion_rate_pct": round(float(row["c"]) * 100.0, 4),
                "visit_rate_pct": round(float(row["v"]) * 100.0, 4),
                "exposure_rate_pct": round(float(row["e"]) * 100.0, 4),
            }

        if force or not val_pq.exists():
            print("[dataset] Building unbiased stratified Validation (1.0M) ...")
            val_stats = _sample_stratified_pool(
                con, full_sql, split_id=1, target_rows=int(data_cfg["val_sample_rows"]),
                out_sql=val_sql, seed_offset=202,
            )
        else:
            row = con.execute(
                f"SELECT COUNT(*) AS rows, AVG(CAST(treatment AS DOUBLE)) AS t, AVG(CAST(conversion AS DOUBLE)) AS c, "
                f"AVG(CAST(visit AS DOUBLE)) AS v, AVG(CAST(exposure AS DOUBLE)) AS e FROM read_parquet('{val_sql}')"
            ).fetchdf().iloc[0]
            val_stats = {
                "pool_rows": None,
                "materialized_rows": int(row["rows"]),
                "treatment_share_pct": round(float(row["t"]) * 100.0, 4),
                "conversion_rate_pct": round(float(row["c"]) * 100.0, 4),
                "visit_rate_pct": round(float(row["v"]) * 100.0, 4),
                "exposure_rate_pct": round(float(row["e"]) * 100.0, 4),
            }

        if force or not holdout_pq.exists():
            print("[dataset] Materializing full unseen Holdout (~2.80M) ...")
            feature_sql = ", ".join(FEATURE_COLS)
            con.execute(
                f"""
                COPY (
                    SELECT row_id, split_id, {feature_sql}, treatment, conversion, visit, exposure
                    FROM read_parquet('{full_sql}')
                    WHERE split_id = 2
                ) TO '{holdout_sql}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 250000);
                """
            )
        hrow = con.execute(
            f"SELECT COUNT(*) AS rows, AVG(CAST(treatment AS DOUBLE)) AS t, AVG(CAST(conversion AS DOUBLE)) AS c, "
            f"AVG(CAST(visit AS DOUBLE)) AS v, AVG(CAST(exposure AS DOUBLE)) AS e FROM read_parquet('{holdout_sql}')"
        ).fetchdf().iloc[0]
        holdout_stats = {
            "pool_rows": int(hrow["rows"]),
            "materialized_rows": int(hrow["rows"]),
            "treatment_share_pct": round(float(hrow["t"]) * 100.0, 4),
            "conversion_rate_pct": round(float(hrow["c"]) * 100.0, 4),
            "visit_rate_pct": round(float(hrow["v"]) * 100.0, 4),
            "exposure_rate_pct": round(float(hrow["e"]) * 100.0, 4),
        }

        # Verify zero row_id overlap across all 3 materialized datasets
        overlap_tv = int(
            con.execute(
                f"SELECT COUNT(*) FROM read_parquet('{train_sql}') t JOIN read_parquet('{val_sql}') v USING (row_id)"
            ).fetchone()[0]
        )
        overlap_th = int(
            con.execute(
                f"SELECT COUNT(*) FROM read_parquet('{train_sql}') t JOIN read_parquet('{holdout_sql}') h USING (row_id)"
            ).fetchone()[0]
        )
        overlap_vh = int(
            con.execute(
                f"SELECT COUNT(*) FROM read_parquet('{val_sql}') v JOIN read_parquet('{holdout_sql}') h USING (row_id)"
            ).fetchone()[0]
        )
        if overlap_tv or overlap_th or overlap_vh:
            raise AssertionError(
                f"Dataset split overlap detected: tv={overlap_tv}, th={overlap_th}, vh={overlap_vh}"
            )
    finally:
        con.close()

    splits_payload = {
        "feature_cols": FEATURE_COLS,
        "forbidden_features": sorted(FORBIDDEN_FEATURES),
        "zero_row_id_overlap": True,
        "train": train_stats,
        "validation": val_stats,
        "holdout": holdout_stats,
    }
    update_metrics_summary("splits", splits_payload)
    print(
        f"[dataset] Ready | Train={train_stats['materialized_rows']:,} | "
        f"Val={val_stats['materialized_rows']:,} | Holdout={holdout_stats['materialized_rows']:,}"
    )
    return splits_payload


def main() -> None:
    build_stratified_splits()


if __name__ == "__main__":
    main()
