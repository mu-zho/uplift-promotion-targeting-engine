"""Out-of-core download and DuckDB Parquet conversion for Criteo Uplift v2.1 (13.98M rows)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import duckdb
import httpx

from src.utils.config import load_config, resolve_path


def download_criteo_uplift(cfg: dict[str, Any] | None = None, force: bool = False) -> Path:
    """Stream-download criteo-research-uplift-v2.1.csv.gz if missing or incomplete."""
    cfg = cfg or load_config()
    data_cfg = cfg["data"]
    raw_path = resolve_path(data_cfg["raw_gz_path"])
    raw_path.parent.mkdir(parents=True, exist_ok=True)

    if not force and raw_path.exists() and raw_path.stat().st_size > 250_000_000:
        print(f"[ingest] Reusing existing raw archive: {raw_path} ({raw_path.stat().st_size / 1e6:.2f} MB)")
        return raw_path

    urls = [data_cfg["primary_url"], data_cfg["fallback_url"]]
    last_exc: Exception | None = None
    for url in urls:
        tmp_path = raw_path.with_suffix(".gz.tmp")
        try:
            print(f"[ingest] Downloading Criteo Uplift v2.1 from {url} ...")
            with httpx.stream("GET", url, follow_redirects=True, timeout=300.0) as resp:
                resp.raise_for_status()
                downloaded = 0
                with tmp_path.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                        fh.write(chunk)
                        downloaded += len(chunk)
            if downloaded < 250_000_000:
                raise RuntimeError(f"Downloaded file unexpectedly small: {downloaded} bytes")
            os.replace(tmp_path, raw_path)
            print(f"[ingest] Saved {raw_path} ({downloaded / 1e6:.2f} MB)")
            return raw_path
        except Exception as exc:
            last_exc = exc
            if tmp_path.exists():
                tmp_path.unlink()
            print(f"[ingest] Download attempt failed for {url}: {exc}")

    raise RuntimeError(f"Failed to download Criteo Uplift v2.1 from all mirrors: {last_exc}")


def convert_to_parquet(cfg: dict[str, Any] | None = None, force: bool = False) -> Path:
    """Stream-convert raw .csv.gz into typed float32/int8 Parquet with deterministic split_id."""
    cfg = cfg or load_config()
    data_cfg = cfg["data"]
    raw_path = resolve_path(data_cfg["raw_gz_path"])
    parquet_path = resolve_path(data_cfg["full_parquet_path"])
    parquet_path.parent.mkdir(parents=True, exist_ok=True)

    if not force and parquet_path.exists() and parquet_path.stat().st_size > 200_000_000:
        print(f"[ingest] Reusing existing Parquet: {parquet_path} ({parquet_path.stat().st_size / 1e6:.2f} MB)")
        return parquet_path

    if not raw_path.exists():
        download_criteo_uplift(cfg=cfg, force=False)

    train_cutoff = int(data_cfg["train_pool_pct"])
    val_cutoff = train_cutoff + int(data_cfg["val_pool_pct"])
    mem_limit = data_cfg["duckdb_memory_limit"]
    threads = int(data_cfg["duckdb_threads"])

    raw_sql_path = raw_path.as_posix()
    out_sql_path = parquet_path.as_posix()

    con = duckdb.connect(database=":memory:")
    try:
        con.execute(f"SET memory_limit='{mem_limit}';")
        con.execute(f"SET threads={threads};")
        con.execute("SET preserve_insertion_order=false;")

        col_spec = (
            "{"
            "'f0': 'FLOAT', 'f1': 'FLOAT', 'f2': 'FLOAT', 'f3': 'FLOAT', "
            "'f4': 'FLOAT', 'f5': 'FLOAT', 'f6': 'FLOAT', 'f7': 'FLOAT', "
            "'f8': 'FLOAT', 'f9': 'FLOAT', 'f10': 'FLOAT', 'f11': 'FLOAT', "
            "'treatment': 'TINYINT', 'conversion': 'TINYINT', "
            "'visit': 'TINYINT', 'exposure': 'TINYINT'"
            "}"
        )

        query = f"""
        COPY (
            WITH numbered AS (
                SELECT
                    CAST(row_number() OVER () AS BIGINT) AS row_id,
                    f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11,
                    treatment, conversion, visit, exposure
                FROM read_csv('{raw_sql_path}', header=true, columns={col_spec})
            )
            SELECT
                row_id,
                CASE
                    WHEN (hash(row_id + 42) % 100) < {train_cutoff} THEN CAST(0 AS TINYINT)
                    WHEN (hash(row_id + 42) % 100) < {val_cutoff} THEN CAST(1 AS TINYINT)
                    ELSE CAST(2 AS TINYINT)
                END AS split_id,
                f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11,
                treatment, conversion, visit, exposure
            FROM numbered
        ) TO '{out_sql_path}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 250000);
        """
        print(f"[ingest] Streaming DuckDB CSV.GZ -> ZSTD Parquet at {parquet_path} ...")
        con.execute(query)
    finally:
        con.close()

    print(f"[ingest] Built {parquet_path} ({parquet_path.stat().st_size / 1e6:.2f} MB)")
    return parquet_path


def main() -> None:
    cfg = load_config()
    download_criteo_uplift(cfg=cfg)
    convert_to_parquet(cfg=cfg)


if __name__ == "__main__":
    main()
