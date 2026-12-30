# nl-bess-coopt: Dutch BESS Imbalance and Day-Ahead Co-Optimization Engine

A production-grade Python system that forecasts 15-minute Dutch Day-Ahead electricity prices (EPEX SPOT NL) and TenneT imbalance regimes, then co-optimizes a grid-scale Battery Energy Storage System (BESS) across Day-Ahead arbitrage and passive balancing using Stochastic Model Predictive Control (MPC) with Conditional Value-at-Risk (CVaR) tail-risk management and cycle degradation penalties.

## Dutch Power Market Motivation

The Dutch bidding zone (`NL`) presents two structural features that make probabilistic co-optimization essential for grid-scale storage assets:

1. **15-Minute Day-Ahead MTUs (EPEX SPOT NL):** Since October 1, 2025, Day-Ahead clearing operates at 15-minute Market Time Units (96 PTUs/day), with gate closure at `12:00 CET` on `D-1`. Pre-October 2025 hourly series are forward-filled onto a strict 15-minute UTC grid with an explicit `is_15min_native` flag.
2. **TenneT Imbalance Settlement (`verrekenprijzen`):** Real-time deviations from Day-Ahead nominations are settled per 15-minute PTU:
   - **States `-1`, `0`, `+1` (Single Pricing):** `price_shortage == price_surplus`. Passive balancing earns the single imbalance price when helping restore system balance.
   - **State `2` (Dual Pricing):** Both upward and downward balancing reserves activated in the same PTU (`price_shortage > price_surplus`), penalizing both long and short deviations simultaneously.

### Reference BESS Asset Specification
- **Power / Energy Rating:** `10.0 MW` / `20.0 MWh` (2-hour duration)
- **Usable State-of-Charge (SoC):** `10%` to `90%` (`2.0 MWh` to `18.0 MWh`; `16.0 MWh` usable)
- **Time Resolution:** `dt = 0.25 h` (15-minute PTU, 96 PTUs/day)
- **Efficiency:** `eta_charge = 0.94`, `eta_discharge = 0.94` (`88.36%` round-trip)
- **Degradation Penalty:** `12.0 EUR/MWh` cycled throughput
- **Warranty Limit:** Maximum `2.0` full-equivalent discharge cycles per day (`32.0 MWh/day`)

## System Architecture

```text
+------------------------------------------------------------------------------+
|                            DATA INGESTION LAYER                              |
|  ENTSO-E Client (DA + Wind/Solar/Load)  |  TenneT Client (Rate-Limited)      |
|  Synthetic NL 15-Min Market Bootstrap (Offline / CI Deterministic Mode)      |
+--------------------------------------+---------------------------------------+
                                       |
                                       v
+------------------------------------------------------------------------------+
|                   DUCKDB + POLARS LEAKAGE-FREE FEATURE PIPELINE              |
|  - Strict UTC alignment + Europe/Amsterdam DST-safe local delivery dates     |
|  - DA features: D-2 / D-7 lags + D-2 daily stats + exogenous day-D forecasts |
|  - Imbalance features: >= 2 PTU settlement publication lag (t-2, t-3, t-4)   |
|  - Automated quality gates & bitwise anti-leakage unit test proofs           |
+--------------------------------------+---------------------------------------+
                                       |
                                       v
+------------------------------------------------------------------------------+
|                 PROBABILISTIC FORECASTING & CONFORMAL LAYER                  |
|  - LightGBM Multi-Quantile DA Forecaster (q10, q50, q90) + Split CQR on Val  |
|  - LightGBM 4-State TenneT Regime Classifier (-1, 0, +1, 2) + Spread Quant.  |
|  - Scenario Generator: S discrete price paths with asymmetric State-2 wedge  |
+--------------------------------------+---------------------------------------+
                                       |
                                       v
+------------------------------------------------------------------------------+
|                  HIGHS OPTIMIZATION & WALK-FORWARD SIMULATOR                 |
|  1. Heuristic_Baseline        (Lowest-k / Highest-k DA rule)                 |
|  2. Deterministic_DA_MILP     (Exact 96-PTU DA MILP on q50 forecast)         |
|  3. Stochastic_CoOpt_MPC      (Two-stage rolling CVaR MPC with HiGHS)        |
|  4. Perfect_Foresight_Oracle  (Realized DA + Imbalance theoretical bound)    |
+--------------------------------------+---------------------------------------+
                                       |
                                       v
+------------------------------------------------------------------------------+
|                      OBSERVABILITY & EXECUTIVE DASHBOARD                     |
|  MLflow SQLite Tracker (Port 5001)  |  3-Page Streamlit + Plotly App (8501)  |
+------------------------------------------------------------------------------+
```

## Verified Benchmark Results

Results below are generated directly from the full-scale non-`--quick` end-to-end run (`python run_pipeline.py --stage all --synthetic` -> `models/artifacts/leaderboard.csv`, 120 train / 30 val / 30 test days = 2,880 held-out 15-min PTUs, 250 LightGBM trees, `seed=42`):

| Strategy | Net PnL (EUR) | EUR/MW/yr | DA Capture (%) | Full Capture (%) | MtM Sharpe | MtM Sortino | MtM Max DD (EUR) | Cycles/Day | Solver (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Full_CoOpt_Oracle` | 205,943.39 | 250,564.46 | 504.89 | 100.00 | 88.133 | N/A | 294.83 | 1.525 | 12.57 |
| `DA_Perfect_Foresight_Oracle` | 40,789.71 | 49,627.48 | 100.00 | 19.81 | 43.565 | N/A | 399.72 | 1.590 | 11.01 |
| `Stochastic_CoOpt_MPC` | 30,223.65 | 36,772.10 | 74.10 | 14.68 | 30.599 | N/A | 826.89 | 1.156 | 16.55 |
| `Deterministic_DA_MILP` | 30,198.78 | 36,741.85 | 74.04 | 14.66 | 31.154 | N/A | 826.89 | 1.154 | 9.56 |
| `Heuristic_Baseline` | 28,397.52 | 34,550.32 | 69.62 | 13.79 | 27.602 | N/A | 826.89 | 0.940 | 0.22 |

**Probabilistic Forecast Diagnostics (30-Day Held-Out Test Split):**
- Split Conformal Coverage (target `90.0%`): **87.95%** (CQR 90% avg band width tightened from `57.53` to **50.62 EUR/MWh**)
- Mean Quantile Pinball Loss (`q10`, `q50`, `q90`): **4.3322 EUR/MWh**
- Class-Balanced TenneT Regime Classifier (`class_weight="balanced"`): **State-2 (Dual Pricing) Recall = 18.72%** (up 6.5x from `2.9%` unweighted), Macro-F1 = **0.2775**, Brier = **0.7547**

**Methodology & Empirical Findings:**
- **Mark-to-Market (MtM) Accounting:** `MtM_Equity_t = Cumulative_Cash_PnL_t + (E_t - E_init) * price_da_t` ensures battery charging working capital is never falsely reported as drawdown (`MtM Max DD = 826.89 EUR` vs. `~2,120 EUR` raw intraday cashflow dip). Sortino requires at least 5 negative MtM days and reports `N/A` otherwise to prevent noisy small-sample spikes.
- **Dual-Oracle Benchmarking:** Separating `DA_Perfect_Foresight_Oracle` from `Full_CoOpt_Oracle` shows realistic optimizers capture **74.10%** of theoretical Day-Ahead arbitrage value (`+2,222 EUR/MW/yr` over the heuristic baseline).
- **Honest Passive-Balancing Finding (30-Min Lag):** Under strict 30-minute lagged settlement features (`t-2..t-4`), `Stochastic_CoOpt_MPC` earned **+52.01 EUR** in realized TenneT imbalance revenue across 19 high-conviction PTUs (`+24.86 EUR` net alpha after incremental degradation vs. `Deterministic_DA_MILP`). Achieving large, consistent passive-balancing alpha in production motivates ingesting live 12-second/1-minute TenneT `balansdelta` telemetry.

## Mathematical Formulation

### 1. Battery State-of-Charge Dynamics
For each 15-minute PTU $t$ with $\Delta t = 0.25\,\text{h}$, binary exclusivity $z_t \in \{0, 1\}$, and $P_{\text{chg}, t} \le P_{\max}(1 - z_t)$, $P_{\text{dis}, t} \le P_{\max} z_t$:

$$E_{t+1} = E_t + \left(\eta_{\text{chg}} P_{\text{chg}, t} - \frac{1}{\eta_{\text{dis}}} P_{\text{dis}, t}\right) \Delta t, \quad E_{\min} \le E_t \le E_{\max}$$

Subject to the daily warranty cycle cap:

$$\sum_{t \in \text{day}} P_{\text{dis}, t} \Delta t \le N_{\text{cycles}}^{\max} (E_{\max} - E_{\min})$$

### 2. TenneT PTU Settlement PnL
With physical export $P_{\text{phys}, t} = P_{\text{dis}, t} - P_{\text{chg}, t}$, Day-Ahead nomination $P_{\text{DA}, t} \in [-P_{\max}, +P_{\max}]$, and imbalance deviation $\Delta P_t = P_{\text{phys}, t} - P_{\text{DA}, t}$:

$$\text{PnL}_t = \left[\pi_{\text{DA}, t} P_{\text{DA}, t} + \pi_{\text{surplus}, t} \max(\Delta P_t, 0) - \pi_{\text{shortage}, t} \max(-\Delta P_t, 0) - c_{\text{deg}} (P_{\text{dis}, t} + P_{\text{chg}, t})\right] \Delta t$$

### 3. Two-Stage Stochastic CVaR MPC
Over $S$ discrete price scenarios with probability weights $p_s$ ($\sum_s p_s = 1$) and Rockafellar-Uryasev epigraph variables $\zeta \in \mathbb{R}$, $u_s \ge 0$, $u_s \ge \zeta - R_s$:

$$\max \; (1 - \lambda) \sum_{s=1}^{S} p_s R_s + \lambda \left(\zeta - \frac{1}{1 - \alpha} \sum_{s=1}^{S} p_s u_s\right)$$

with imbalance recourse bounded by $|\Delta P_{s, t}| \le f_{\text{imb}} P_{\max}$.

## Quickstart

### 1. Local Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run End-to-End Pipeline (Offline Synthetic Mode)
```bash
# Fast dry run (~30s): 30 train / 10 val / 10 test days
python run_pipeline.py --stage all --quick --synthetic

# Full synthetic benchmark: 120 train / 30 val / 30 test days
python run_pipeline.py --stage all --synthetic
```

### 3. Run with Live ENTSO-E & TenneT API Keys
```bash
cp .env.example .env
# Populate ENTSOE_API_KEY and TENNET_API_KEY in .env
python run_pipeline.py --stage all
```

### 4. Launch Dashboard & MLflow Locally or via Docker Compose
```bash
# Local Streamlit dashboard (port 8501)
python run_pipeline.py --stage serve

# Local MLflow UI (port 5001, avoids macOS AirPlay conflict on port 5000)
mlflow ui --backend-store-uri sqlite:///data/mlflow/mlruns.db --port 5001

# Full Docker Compose stack (MLflow on :5001 + Streamlit on :8501)
docker compose up --build
```

### 5. Run Linter, Formatter, and Test Suite
```bash
ruff check src/ tests/ dashboard/ run_pipeline.py
black --check src/ tests/ dashboard/ run_pipeline.py
pytest tests/ -v --cov=src --cov-report=term-missing
```

## Repository Structure

```text
nl-bess-coopt/
|-- .github/
|   `-- workflows/
|       `-- ci.yml
|-- configs/
|   |-- battery_params.yaml
|   |-- data_config.yaml
|   |-- forecast_models.yaml
|   `-- optimizer_config.yaml
|-- dashboard/
|   |-- __init__.py
|   |-- app.py
|   `-- pages/
|       |-- 01_strategy_leaderboard.py
|       |-- 02_dispatch_inspector.py
|       `-- 03_forecast_diagnostics.py
|-- data/
|   |-- raw/.gitkeep
|   |-- processed/.gitkeep
|   `-- mlflow/.gitkeep
|-- models/
|   |-- checkpoints/.gitkeep
|   `-- artifacts/
|       |-- .gitkeep
|       `-- leaderboard.csv
|-- src/
|   |-- __init__.py
|   |-- data/
|   |   |-- __init__.py
|   |   |-- entsoe_client.py
|   |   |-- tennet_client.py
|   |   |-- synthetic_market.py
|   |   |-- feature_pipeline.py
|   |   `-- quality_checks.py
|   |-- forecasting/
|   |   |-- __init__.py
|   |   |-- da_price_model.py
|   |   |-- imbalance_model.py
|   |   `-- conformal.py
|   |-- optimization/
|   |   |-- __init__.py
|   |   |-- battery_model.py
|   |   |-- heuristic_baseline.py
|   |   |-- milp_baseline.py
|   |   `-- stochastic_mpc.py
|   |-- backtest/
|   |   |-- __init__.py
|   |   |-- settlement.py
|   |   |-- metrics.py
|   |   `-- simulator.py
|   |-- tracking/
|   |   |-- __init__.py
|   |   `-- mlflow_logger.py
|   `-- utils/
|       |-- __init__.py
|       |-- config_parser.py
|       `-- logger.py
|-- tests/
|   |-- conftest.py
|   |-- test_config_and_utils.py
|   |-- test_data_pipeline.py
|   |-- test_leakage.py
|   |-- test_forecasting.py
|   |-- test_optimization.py
|   |-- test_settlement_pnl.py
|   `-- test_dashboard.py
|-- Dockerfile
|-- docker-compose.yaml
|-- .dockerignore
|-- .env.example
|-- .gitignore
|-- pyproject.toml
|-- requirements.txt
|-- run_pipeline.py
`-- README.md
```
