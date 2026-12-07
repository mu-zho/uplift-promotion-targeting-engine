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

Standard response-propensity models target high-probability buyers even when they would convert organically without a voucher. Under Base Case unit economics (`V = $100` margin, `D = $25` voucher discount, `c_ad = $0.05` impression cost), Blanket Targeting (`100%` reach) loses **-$28,867** on the `2,796,419`-user unseen Holdout (`$124,455` wasted on Sure Things), and Propensity Top-20% spends **$113,649** subsidizing Sure Things for **$78,314** net profit (`33.8%` ROI). The Cannibalization-Aware Optimizer targets only the **5.82%** Persuadables (`162,742` users), delivering **$98,596** Holdout net profit (**87.2%** ROI, `+$20,282` lift over Propensity Top-20% on **51.2%** less spend, `+$127,463` over Blanket) with **$0** wasted Sure-Things subsidies:

| Policy | Holdout Reach | Total Spend ($) | Sure-Things Waste ($) | Realized IPW Net Profit ($) | Incremental ROI | Lift vs Propensity Top-20% |
|---|---:|---:|---:|---:|---:|---:|
| **Blanket Targeting (100%)** | `100.00%` | `$354,867` | `$124,455` | `-$28,867` | `-8.1%` | `-$107,181` |
| **Propensity Top-20%** | `20.00%` | `$231,894` | `$113,649` | `$78,314` | `33.8%` | Baseline |
| **Naive Uplift-Only (Ignore D)** | `15.38%` | `$216,724` | `$102,954` | `$86,006` | `39.7%` | `+$7,692` |
| **Distilled Policy Tree (Depth 4)** | `5.41%` | `$114,476` | `$34,068` | **`$102,406`** | **`89.5%`** | `+$24,091` |
| **Cannibalization-Aware Optimizer** | **`5.82%`** | **`$113,072`** | **`$0`** | **`$98,596`** | **`87.2%`** | **`+$20,282` (`51.2%` less spend)** |

> **Why Qini parity hides cannibalization:** On Holdout IPW ranking alone, Validation winner `S-Learner` (`+0.528/1k` Qini, `+0.575/1k` on Val) and `Propensity Baseline` (`+0.528/1k`) achieve nearly identical conversion-lift curves. Incorporating `D * mu1(x)` into the objective separates true Persuadables (`5.82%` population, `+$98,596`) from high-baseline Sure Things (`19.18%`, `-$23,990` if targeted) and Lost Causes (`74.99%`, `-$99,580`), driving `R2 = 0.9946` decile calibration (`+80.99 bps` top decile vs `+0.68 bps` bottom decile).

<p>
  <img src="reports/figures/qini_uplift_curves.png" width="49%" alt="Holdout IPW Qini Curves Across Five Causal Models" />
  <img src="reports/figures/profit_policy_comparison.png" width="49%" alt="Holdout Net Incremental Profit Comparison Across Targeting Policies" />
</p>

### Unit Economics Sensitivity & Confounding Stress Analysis (Holdout `2,796,419` Users)

Evaluated across four margin/discount regimes using Horvitz-Thompson IPW estimation (`e = 0.85`), plus a 5-draw Monte Carlo stress test on a `200,000`-user Holdout subset (`25%` low-`mu0` treated dropout + `N(1, 0.15)` CATE noise):

| Scenario | Margin / Voucher / Ad (`V / D / c_ad`) | Optimizer Reach | Optimizer Net Profit | Optimizer ROI | Propensity Top-20% Profit | Blanket Profit |
|---|---|---:|---:|---:|---:|---:|
| **Conservative** | `$80 / $25 / $0.07` | `2.34%` | `$40,485` | `57.1%` | `$5,086` | `-$149,995` |
| **Base Case (Config Default)** | `$100 / $25 / $0.05` | **`5.82%`** | **`$98,596`** | **`87.2%`** | **`$78,314`** | **`-$28,867`** |
| **Margin-Rich** | `$130 / $20 / $0.04` | `12.61%` | `$220,628` | `154.4%` | `$217,756` | `$139,907` |
| **Pure AdTech (No Voucher)** | `$100 / $0 / $0.05` | `15.38%` | `$281,229` | `1308.0%` | `$282,243` | `$186,179` |

- **Confounding & Noise Stress Test:** Under simulated observational dropout and CATE/baseline score noise across 5 draws, subset Optimizer profit moves from `$9,016` to `$10,845` mean (`+20.29%` shift, positive in `5/5` draws).

---

## System Architecture

```mermaid
flowchart LR
    A["Criteo Uplift v2.1 (13.98M rows)"] --> B["DuckDB Out-of-Core Parquet + Pandera Audit"]
    B --> C["Deterministic Stratified Splits (3M Train / 1M Val / 2.80M Holdout)"]
    C --> D["LightGBM Causal Suite (Propensity, S, T, X, 2-Fold DR-Learner)"]
    D --> E["Validation IPW Qini Selection + TreeSHAP CATE Drivers"]
    E --> F["Cannibalization Optimizer + Depth-4 Distilled Policy Tree"]
    B --> G["3-Layer Governance: SRM, SMD Balance, Evidently RTB Drift"]
    F --> H["FastAPI Service & 4-Tab Streamlit Simulator"]
```

A centralized configuration ([`configs/config.yaml`](configs/config.yaml)) and single-source metrics store ([`reports/metrics_summary.json`](reports/metrics_summary.json)) drive DuckDB streaming ingestion, MLflow experiment tracking, FastAPI serving (`/score-user`, `/optimize-campaign`, Swagger `/docs`), and the 4-tab Streamlit simulator.

---

## Key Engineering Decisions

- **Full 13.98M RCT Audit & Non-Compliance Discipline ([`src/data/validate.py`](src/data/validate.py)):** DuckDB streams the `311.42 MB` `.csv.gz` archive into a `127.81 MB` typed ZSTD Parquet without exceeding `4 GB` RAM. Full-population checks confirm `13,979,592` rows, `0` nulls, exact `85.00% / 15.00%` assignment (`SRM p = 0.9989`), `0` control-arm exposure violations, `3.60%` treated RTB compliance (`428,212` exposed), `+11.52 bps` Conversion ITT ATE (`+3.20 pp` Wald LATE), and `+1.03 pp` Visit ITT ATE (`+28.70 pp` Wald LATE).
- **Strict ITT Anti-Leakage & Split Isolation ([`src/features/build_dataset.py`](src/features/build_dataset.py), [`tests/test_anti_leakage.py`](tests/test_anti_leakage.py)):** Model training uses strictly pre-treatment covariates `f0..f11`. Post-treatment `exposure`, `visit`, `conversion`, `treatment`, `row_id`, and `split_id` are structurally blocked via `assert_clean_feature_matrix`. Deterministic stratified sampling guarantees exact `85/15` ratios and zero `row_id` overlap across Train (`3,000,000`), Val (`1,000,000`), and full unseen Holdout (`2,796,419`).
- **Meta-Learner Selection, TreeSHAP & Policy Tree Distillation ([`src/models/train_uplift.py`](src/models/train_uplift.py), [`src/models/policy_optimizer.py`](src/models/policy_optimizer.py)):** Benchmarks 5 regularized LightGBM estimators tracked in MLflow SQLite (`S-Learner` wins Val Qini at `+0.575/1k` vs `X-Learner` `+0.537/1k` and `DR-Learner` `+0.536/1k`). TreeSHAP identifies `f8` (`39.5%`), `f2` (`18.8%`), and `f9` (`12.7%`) as primary CATE drivers. Distilling Base Case profit into a depth-4 `DecisionTreeRegressor` yields 9 auditable business rules with `9/9` Holdout profit sign concordance (`$102,406` Holdout profit, `89.5%` ROI).
- **3-Layer Governance & Evidently RTB Selection-Bias Proof ([`src/monitoring/governance_audit.py`](src/monitoring/governance_audit.py)):** All 12 covariates pass `|SMD| < 0.05` (`max = 0.0488`) with Logistic Propensity `AUC = 0.5081` (`P05-P95: 0.843-0.865`), confirming positivity. Evidently AI finds **0/12** drifted features between `Train` and `Holdout` (`0.00%`), whereas comparing `Exposed Treated (T=1, exposure=1)` against `Unexposed Treated (T=1, exposure=0)` triggers **12/12** drifted features (`100.00%`, `f3 Wasserstein = 2.47`), proving that filtering on ad exposure introduces severe RTB auction selection bias.

<p>
  <img src="reports/figures/shap_cate_drivers.png" width="49%" alt="Top TreeSHAP Drivers of Treatment Uplift" />
  <img src="reports/figures/persuasion_quadrants.png" width="49%" alt="4-Quadrant Persuasion Economics" />
</p>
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
│   └── data/                       # Compact tracked demo bundle (3.08 MB total, 0.61 MB model)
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
│   ├── models/{train_uplift.py,policy_optimizer.py} # Causal meta-learners, Policy Tree, IPW & Knapsack OR
│   ├── monitoring/governance_audit.py # Positivity check & Evidently Split vs RTB Selection-Bias drift
│   ├── reporting/build_figures.py  # Static PNG figure builder from metrics_summary.json
│   └── utils/config.py             # Config & atomic JSON state helpers
├── tests/                          # 28 automated tests (RCT/SMD, anti-leakage, Qini, OR, API, AppTest)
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
