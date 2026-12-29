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

Results below are generated directly from the verified `--quick --synthetic` end-to-end run (`models/artifacts/leaderboard.csv`, 30 train / 10 val / 10 test days, `seed=42`):

| Strategy | Net PnL (EUR) | EUR/MW/yr | Capture (%) | Daily Sharpe | Daily Sortino | Max DD (EUR) | Cycles/Day | Solver (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Perfect_Foresight_Oracle` | 64,965.00 | 237,122.24 | 100.00 | 57.396 | 57.396 | 1,342.53 | 1.275 | 11.991 |
| `Deterministic_DA_MILP` | 5,330.93 | 19,457.90 | 8.21 | 23.342 | 156.873 | 2,120.10 | 0.940 | 11.287 |
| `Stochastic_CoOpt_MPC` | 5,117.64 | 18,679.40 | 7.88 | 24.475 | 218.522 | 1,862.83 | 0.917 | 16.643 |
| `Heuristic_Baseline` | 4,826.45 | 17,616.56 | 7.43 | 21.117 | 100.629 | 2,113.81 | 0.901 | 0.224 |

**Probabilistic Forecast Diagnostics (Held-Out Test Split):**
- Split Conformal Coverage (target `90.0%`): **89.48%**
- Mean Quantile Pinball Loss (`q10`, `q50`, `q90`): **4.0577 EUR/MWh**
- `Stochastic_CoOpt_MPC` achieves the highest risk-adjusted **Daily Sharpe (24.475)**, highest **Daily Sortino (218.522)**, and lowest **Max Drawdown (1,862.83 EUR)** among all realistic non-oracle strategies.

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
