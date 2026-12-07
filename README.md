# Uplift Promotion Targeting & Causal ROI Engine

[![CI](https://github.com/mu-zho/uplift-promotion-targeting-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/mu-zho/uplift-promotion-targeting-engine/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.57%2B-FF4B4B?logo=streamlit&logoColor=white)
![Ruff](https://img.shields.io/badge/Lint-Ruff-261230?logo=ruff&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Causal uplift modeling, interpretable policy tree distillation, and cannibalization-aware promotion optimization built on all 13,979,592 rows of Criteo Uplift v2.1. Replaces naive propensity targeting with net incremental profit optimization (`V * tau(x) - D * mu1(x) - c_ad`) to eliminate voucher subsidies wasted on organic buyers ("Sure Things"). All numbers below come from [`reports/metrics_summary.json`](reports/metrics_summary.json) and match [`docs/Uplift_Promotion_Targeting_Case_Study.pdf`](docs/Uplift_Promotion_Targeting_Case_Study.pdf).

**Live Demo:** [Open Interactive Streamlit Promotion Simulator](https://uplift-promotion-targeting-engine.streamlit.app/) | [View 9-Slide Case Study PDF](docs/Uplift_Promotion_Targeting_Case_Study.pdf)

---

## Business Impact & Executive Summary

Standard response-propensity models target high-probability buyers even when they would convert organically without a voucher. Under Base Case unit economics (`V = $100` margin, `D = $25` voucher discount, `c_ad = $0.05` impression cost), Blanket Targeting (`100%` reach) loses **-$28,867** on the `2,796,419`-user unseen Holdout (`$87,985` wasted on Sure Things), and Propensity Top-20% spends **$78,301** subsidizing Sure Things for **$77,649** net profit (`33.5%` ROI). The Cannibalization-Aware Optimizer targets only the **9.42%** Persuadables (`263,508` users), delivering **$96,911** Holdout net profit (**64.0%** ROI, `+$19,262` lift over Propensity Top-20% on **34.7%** less spend, `+$125,777` over Blanket) with **$0** wasted Sure-Things subsidies:

| Policy | Holdout Reach | Total Spend ($) | Sure-Things Waste ($) | Realized IPW Net Profit ($) | Incremental ROI | Lift vs Propensity Top-20% |
|---|---:|---:|---:|---:|---:|---:|
| **Blanket Targeting (100%)** | `100.00%` | `$354,867` | `$87,985` | `-$28,867` | `-8.1%` | `-$106,515` |
| **Propensity Top-20%** | `20.00%` | `$231,893` | `$78,301` | `$77,649` | `33.5%` | Baseline |
| **Naive Uplift-Only (Ignore D)** | `17.20%` | `$222,447` | `$70,977` | `$82,317` | `37.0%` | `+$4,669` |
| **Distilled Policy Tree (Depth 4)** | `5.60%` | `$158,561` | `$31,771` | **`$100,226`** | **`63.2%`** | `+$22,577` |
| **Cannibalization-Aware Optimizer** | **`9.42%`** | **`$151,461`** | **`$0`** | **`$96,911`** | **`64.0%`** | **`+$19,262` (`34.7%` less spend)** |

> **Why Qini parity hides cannibalization:** Across the 6 benchmarked estimators, Validation-calibrated `S-Learner` (`scale = 1.3052`, Holdout Qini `+0.5288/1k`, Val Profit `$48,216`) outperforms `Propensity Baseline` (`+0.5272/1k`), `X-Learner` (`+0.5041/1k`), Orthogonal `R-Learner` (`+0.4984/1k`), Cross-Fitted `DR-Learner` (`+0.4794/1k`), and `T-Learner` (`+0.3990/1k`). Under `0.29%` conversion sparsity, shared-tree Bernoulli log-loss avoids L2 pseudo-outcome variance (`mu1 ECE = 0.000254`, decile correlation `r = 0.9993`, `R2 = 0.8995`, `+79.69 bps` top decile vs `+0.47 bps` bottom decile). Adding `D * mu1(x)` isolates true Persuadables (`9.42%`, `+$96,911`) from Sure Things (`15.52%`, `-$23,560` if targeted) and Lost Causes (`75.01%`, `-$98,980`).

<p>
  <img src="reports/figures/qini_uplift_curves.png" width="49%" alt="Holdout IPW Qini Curves Across Six Estimators" />
  <img src="reports/figures/profit_policy_comparison.png" width="49%" alt="Holdout Net Incremental Profit Comparison Across Targeting Policies" />
</p>

### Unit Economics Sensitivity & Confounding Stress Analysis (Holdout `2,796,419` Users)

Evaluated across four margin/discount regimes using Horvitz-Thompson IPW estimation (`e = 0.85`), plus a 5-draw Monte Carlo stress test on intact `2,796,419`-row Holdout ground truth with multiplicative score noise (`N(1, 0.20) * tau` and `N(1, 0.15) * mu1`):

| Scenario | Margin / Voucher / Ad (`V / D / c_ad`) | Optimizer Reach | Optimizer Net Profit | Optimizer ROI | Propensity Top-20% Profit | Blanket Profit |
|---|---|---:|---:|---:|---:|---:|
| **Conservative** | `$80 / $25 / $0.07` | `4.51%` | `$50,371` | `45.4%` | `$4,555` | `-$149,995` |
| **Base Case (Config Default)** | `$100 / $25 / $0.05` | **`9.42%`** | **`$96,911`** | **`64.0%`** | **`$77,649`** | **`-$28,867`** |
| **Margin-Rich** | `$130 / $20 / $0.04` | `15.81%` | `$222,241` | `140.7%` | `$216,890` | `$139,907` |
| **Pure AdTech (No Voucher)** | `$100 / $0 / $0.05` | `17.20%` | `$280,717` | `1167.3%` | `$281,577` | `$186,179` |

- **Confounding & Noise Stress Test:** Under score estimation noise evaluated against intact `2.80M` unconfounded Holdout ground truth across 5 draws, Optimizer profit moves from `$96,911` to `$97,347` mean (`+0.45%` shift, positive in `5/5` draws).

---

## System Architecture

```mermaid
flowchart LR
    A["Criteo Uplift v2.1 (13.98M rows)"] --> B["DuckDB Out-of-Core Parquet + Pandera Audit"]
    B --> C["Deterministic Stratified Splits (3M Train / 1M Val / 2.80M Holdout)"]
    C --> D["6-Model Causal Suite (Propensity, S, T, X, DR, R-Learner)"]
    D --> E["Calibrated Val Profit Selection + Counterfactual TreeSHAP"]
    E --> F["Cannibalization Optimizer + Policy Tree + 2D Holdout Bins"]
    B --> G["3-Layer Governance: SRM, SMD Balance, Evidently RTB Drift"]
    F --> H["FastAPI Service & 4-Tab Streamlit Simulator"]
```

A centralized configuration ([`configs/config.yaml`](configs/config.yaml)) and single-source metrics store ([`reports/metrics_summary.json`](reports/metrics_summary.json)) drive DuckDB streaming ingestion, MLflow experiment tracking, FastAPI serving (`/score-user`, `/optimize-campaign`, Swagger `/docs`), and the 4-tab Streamlit simulator backed by `579` profit-boundary-aligned 2D Holdout bins (`0.00%` Base Case simulation parity error).

---

## Key Engineering Decisions

### 1. Full 13.98M RCT Audit & Non-Compliance Discipline

DuckDB streams the `311.42 MB` `.csv.gz` archive into a `127.81 MB` typed ZSTD Parquet without exceeding `4 GB` RAM ([`src/data/validate.py`](src/data/validate.py)). Full-population checks confirm `13,979,592` rows, `0` nulls, exact `85.00% / 15.00%` assignment (`SRM p = 0.9989`), `0` control-arm exposure violations, `3.60%` treated RTB compliance (`428,212` exposed), `+11.52 bps` Conversion ITT ATE (`+3.20 pp` Wald LATE), and `+1.03 pp` Visit ITT ATE (`+28.70 pp` Wald LATE).

### 2. Strict ITT Anti-Leakage & Split Isolation

Model training uses strictly pre-treatment covariates `f0..f11` ([`src/features/build_dataset.py`](src/features/build_dataset.py), [`tests/test_anti_leakage.py`](tests/test_anti_leakage.py)). Post-treatment `exposure`, `visit`, `conversion`, `treatment`, `row_id`, and `split_id` are structurally blocked via `assert_clean_feature_matrix`. Deterministic stratified sampling guarantees exact `85/15` ratios and zero `row_id` overlap across Train (`3,000,000`), Val (`1,000,000`), and full unseen Holdout (`2,796,419`).

### 3. Calibrated Meta-Learner Selection, Counterfactual TreeSHAP & Policy Tree Distillation

Benchmarks 6 LightGBM estimators (`Propensity Baseline`, `S`, `T`, `X`, `Cross-Fitted 2-Fold DR`, and `Orthogonal R-Learner`) using Validation ATE scale calibration (`scale = 1.3052`, gated by Validation profit lift) and Qini gating ([`src/models/train_uplift.py`](src/models/train_uplift.py), [`src/models/policy_optimizer.py`](src/models/policy_optimizer.py)). True counterfactual CATE TreeSHAP (`SHAP(X, T=1) - SHAP(X, T=0)` across `20k` rows) identifies `f2` (`31.86%`), `f0` (`21.43%`), and `f8` (`17.29%`) as primary uplift drivers. Distilling Base Case profit into a depth-4 `DecisionTreeRegressor` yields 8 auditable CRM rules delivering `$100,226` Holdout profit (`63.2%` ROI).

<p>
  <img src="reports/figures/shap_cate_drivers.png" width="49%" alt="Top TreeSHAP Drivers of Treatment Uplift" />
  <img src="reports/figures/persuasion_quadrants.png" width="49%" alt="4-Quadrant Persuasion Economics" />
</p>

### 4. Balanced 3-Layer Governance & Evidently RTB Selection-Bias Proof

All 12 covariates pass `|SMD| < 0.05` (`max = 0.0488`) with Logistic Propensity `AUC = 0.5081` (`P05-P95: 0.843-0.865`), confirming positivity ([`src/monitoring/governance_audit.py`](src/monitoring/governance_audit.py)). On equal `100,000` vs `100,000` sample strata, Evidently AI finds **0/12** drifted features between `Train` and `Holdout` (`0.00%`, max Wasserstein `0.0087`), whereas comparing `Exposed Treated (T=1, exposure=1)` against `Unexposed Treated (T=1, exposure=0)` triggers **12/12** drifted features (`100.00%`, `f3 Wasserstein = 2.48`), proving that conditioning on ad exposure introduces severe RTB auction selection bias.

<p>
  <img src="reports/figures/rct_covariate_balance.png" width="49%" alt="Full 13.98M RCT Covariate Balance" />
  <img src="reports/figures/evidently_selection_drift.png" width="49%" alt="Evidently RTB Selection Bias vs Split Stability" />
</p>

---

## Project Structure

```text
uplift-promotion-targeting-engine/
├── .github/workflows/ci.yml        # GitHub Actions: Ruff + Pytest on every push
├── .python-version                 # Pinned Python 3.12 runtime
├── .streamlit/config.toml          # Dual GitHub Light / Dark theme config
├── app/
│   ├── dashboard.py                # 4-tab Streamlit causal simulator & governance workbench
│   └── data/                       # Compact tracked demo bundle (1.06 MB total, 0.96 MB model)
├── configs/
│   └── config.yaml                 # Centralized URLs, splits, LightGBM & unit-economics params
├── docs/
│   └── Uplift_Promotion_Targeting_Case_Study.pdf # 9-slide minimalist PDF case study
├── reports/
│   ├── figures/                    # 6 tracked Matplotlib analytical PNG charts
│   ├── data_quality_audit.json     # Full 13.98M RCT SRM, SMD, compliance & LATE log
│   └── metrics_summary.json        # Single source of truth for all metrics & drift
├── src/
│   ├── api/main.py                 # FastAPI service (/health, /model-info, /score-user, /optimize-campaign)
│   ├── data/{ingest.py,validate.py} # Criteo v2.1 download, DuckDB Parquet & Pandera/RCT audit
│   ├── features/build_dataset.py   # Stratified 3M/1M/2.80M splits & pre-treatment feature contract
│   ├── models/{train_uplift.py,policy_optimizer.py} # 6-learner suite, Policy Tree, 2D Holdout bins & Knapsack OR
│   ├── monitoring/governance_audit.py # Positivity check & balanced Evidently Split vs RTB drift
│   ├── reporting/build_figures.py  # Static PNG figure builder from metrics_summary.json
│   └── utils/config.py             # Config & atomic JSON state helpers
├── tests/                          # 32 automated tests (RCT/SMD, anti-leakage, Qini, 2D bins, API, AppTest)
├── Dockerfile
├── docker-compose.yml              # API (:8000) + Dashboard (:8501)
├── Makefile
├── pyproject.toml
└── requirements.txt                # Lean runtime dependency list for Streamlit Community Cloud
```

---

## Quickstart

Prerequisites: Python 3.12, `uv`, and Docker (optional). Streamlit Community Cloud, FastAPI, and the automated test suite run directly from `app/data/` and `reports/metrics_summary.json` without downloading the raw Criteo archive.

```bash
# 1. Install dependencies & verify lint/tests
uv sync --all-groups
uv run ruff check .
uv run pytest -v

# 2. Launch FastAPI (/docs) and 4-tab Streamlit simulator (:8501)
make api
make dashboard

# 3. Or run full stack via Docker Compose
docker compose up --build

# 4. Reproduce full 13.98M-row Criteo Uplift v2.1 pipeline
make ingest validate dataset train governance figures
```

---

## License & Author

- Source code licensed under the [MIT License](LICENSE); public randomized ad-targeting data provided by [Criteo AI Lab (Criteo Uplift Prediction v2.1)](https://huggingface.co/datasets/criteo/criteo-uplift).
- Author: **Rifqi Sirojul Muzhoffar (mu-zho)** ([github.com/mu-zho](https://github.com/mu-zho))
