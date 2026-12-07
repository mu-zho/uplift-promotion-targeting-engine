"""Streamlit AppTest, runtime import decoupling, PDF/README SSoT parity, and repo hygiene tests."""

from __future__ import annotations

import re
import subprocess
import sys

from pypdf import PdfReader
from streamlit.testing.v1 import AppTest

from src.utils.config import load_metrics_summary, resolve_path


def test_streamlit_dashboard_renders_without_exceptions() -> None:
    """AppTest must render app/dashboard.py cleanly with 4 tabs and KPI metrics."""
    at = AppTest.from_file(str(resolve_path("app/dashboard.py")), default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 4
    assert len(at.metric) >= 8


def test_policy_optimizer_stays_decoupled_from_heavy_training_deps() -> None:
    """Importing src.models.policy_optimizer must never eagerly load training/ETL libraries."""
    code = (
        "import sys, src.models.policy_optimizer; "
        "heavy = {'polars', 'duckdb', 'pandera', 'mlflow', 'lightgbm', 'shap', 'evidently'} & set(sys.modules); "
        "assert not heavy, f'Unexpected heavy imports: {heavy}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(resolve_path(".")),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_case_study_pdf_has_nine_pages_and_clean_copy() -> None:
    """Verify docs/Uplift_Promotion_Targeting_Case_Study.pdf has 9 slides, SSoT tokens, and clean copy."""
    pdf_path = resolve_path("docs/Uplift_Promotion_Targeting_Case_Study.pdf")
    assert pdf_path.exists()
    reader = PdfReader(str(pdf_path))
    assert len(reader.pages) == 9

    full_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    metrics = load_metrics_summary()
    opt_profit = metrics["optimization"]["holdout_policies"]["Cannibalization-Aware Optimizer"][
        "realized_net_profit_usd"
    ]
    assert "13,979,592" in full_text
    assert f"${opt_profit:,.0f}" in full_text
    assert "\u2014" not in full_text
    for banned in ("seamless", "leverage", "cutting-edge", "end-to-end"):
        assert banned not in full_text.lower()


def test_single_source_of_truth_parity_between_json_and_readme() -> None:
    """Metrics reported in README.md must match reports/metrics_summary.json identically."""
    metrics = load_metrics_summary()
    readme_text = resolve_path("README.md").read_text(encoding="utf-8")

    dq = metrics["data_quality"]
    mod = metrics["modeling"]
    opt = metrics["optimization"]
    gov = metrics["governance"]
    c_opt = opt["holdout_policies"]["Cannibalization-Aware Optimizer"]
    prop = opt["holdout_policies"]["Propensity Top-20%"]

    expected_tokens = [
        f"{dq['total_rows']:,}",
        f"{dq['srm_p_value']:.4f}",
        f"{dq['covariate_balance']['max_abs_smd']:.4f}",
        f"{mod['decile_calibration']['r2']:.4f}",
        f"${c_opt['realized_net_profit_usd']:,.0f}",
        f"${prop['realized_net_profit_usd']:,.0f}",
        f"{c_opt['incremental_roi_pct']:.1f}%",
        f"{gov['rct_integrity']['propensity_auc_rct']:.4f}",
        f"{gov['evidently_rtb_selection_bias']['drifted_columns_count']}/12",
    ]
    for token in expected_tokens:
        assert token in readme_text, f"Expected metric token '{token}' missing from README.md"

    assert "Python-3.12" in readme_text
    assert "https://uplift-promotion-targeting-engine.streamlit.app/" in readme_text


def test_readme_copy_hygiene_has_no_em_dashes_or_cliches() -> None:
    """README copy must avoid em dashes and generic boilerplate wording."""
    readme_text = resolve_path("README.md").read_text(encoding="utf-8")
    assert "\u2014" not in readme_text
    for banned in (
        "seamless",
        "robust",
        "leverage",
        "unlock",
        "cutting-edge",
        "end-to-end",
        "production-grade",
        "actionable insights",
    ):
        assert not re.search(rf"\b{re.escape(banned)}\b", readme_text, flags=re.IGNORECASE), (
            f"Found disallowed phrase '{banned}' in README.md"
        )


def test_repo_hygiene_no_temp_scripts_or_reportlab() -> None:
    """Temporary PDF script, reportlab dep, and agent directories must stay absent from project repo."""
    assert not resolve_path("_build_pdf_tmp.py").exists()
    assert not resolve_path(".agents").exists()
    assert not resolve_path("DESIGN.md").exists()

    pyproject_text = resolve_path("pyproject.toml").read_text(encoding="utf-8").lower()
    assert "reportlab" not in pyproject_text
