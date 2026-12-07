"""FastAPI inference and campaign optimization endpoint contract tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


def test_health_and_model_info_endpoints() -> None:
    """GET /health and /model-info must return 200 OK with verified metadata."""
    r_health = client.get("/health")
    assert r_health.status_code == 200
    body_h = r_health.json()
    assert body_h["status"] == "ok"
    assert body_h["holdout_rows"] > 2_700_000

    r_info = client.get("/model-info")
    assert r_info.status_code == 200
    body_i = r_info.json()
    assert "data_quality" in body_i
    assert "optimization" in body_i
    assert "governance" in body_i


def test_score_user_endpoint_returns_causal_decision() -> None:
    """POST /score-user must return CATE, expected profit, persuasion quadrant, and Policy Tree rule."""
    resp = client.post(
        "/score-user",
        json={"margin_v": 100.0, "discount_d": 25.0, "ad_cost_c": 0.05},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["recommended_action"] in {"TARGET", "SUPPRESS"}
    assert data["persuasion_quadrant"] in {"Persuadables", "Sure Things", "Lost Causes", "Sleeping Dogs"}
    assert len(data["top_covariate_shifts"]) == 5
    assert isinstance(data["policy_tree_rule"], str)


def test_score_user_rejects_invalid_negative_margin() -> None:
    """Negative order margin_v must be rejected with HTTP 422."""
    resp = client.post("/score-user", json={"margin_v": -10.0})
    assert resp.status_code == 422


def test_optimize_campaign_endpoint_respects_budget_and_economics() -> None:
    """POST /optimize-campaign must return positive lift and respect reach/budget limits."""
    resp = client.post(
        "/optimize-campaign",
        json={
            "margin_v": 100.0,
            "discount_d": 25.0,
            "ad_cost_c": 0.05,
            "max_target_share": 0.20,
            "budget_cap_usd": 100000.0,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["optimizer"]["targeted_share_pct"] <= 20.0
    assert data["optimizer"]["realized_net_profit_usd"] > data["blanket_benchmark"]["realized_net_profit_usd"]


def test_optimize_campaign_base_case_beats_propensity() -> None:
    """POST /optimize-campaign on Base Case must deliver positive net profit lift over Propensity."""
    resp = client.post(
        "/optimize-campaign",
        json={"margin_v": 100.0, "discount_d": 25.0, "ad_cost_c": 0.05},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["profit_lift_vs_propensity_usd"] > 0.0
    assert data["optimizer"]["wasted_spend_on_sure_things_usd"] == 0.0
