# ISO-NE Energy Demand Forecasting

A production ML pipeline that forecasts New England electricity grid demand 6 hours ahead, running hourly on a local server with automated retraining.

![Pipeline](https://img.shields.io/badge/pipeline-live-brightgreen) ![Model](https://img.shields.io/badge/model-xgb__v4-blue) ![MAPE](https://img.shields.io/badge/MAPE-5.42%25-orange)

---

## What it does

Predicts total ISO-NE grid load (MW) at time **T+6** using features available at time **T** — weather forecasts, demand lags, solar position, and calendar signals. Runs every hour via Airflow, stores predictions in PostgreSQL, and surfaces results in a Streamlit dashboard.

**Live pipeline stats (as of May 2026):**
- Hourly predictions since March 2026
- xgb_v4: 712 MW RMSE / 3.97% MAPE on Aug 2025 out-of-sample holdout
- 0 MW bias on Aug OOS — fixed via solar position features

---

## Architecture

```
ISO-NE API ──┐
             ├──► forecast_dag (hourly) ──► feature_store ──► xgb_v4 ──► latest_predictions
Open-Meteo ──┘                                                             │
                                                                           ▼
retrain_dag (weekly) ──► train candidate ──► evaluate ──► promote       dashboard.py
                                                                        (Streamlit)
```

**Stack:** Python 3.14 · XGBoost · PostgreSQL 16 · Airflow 3.x · Streamlit

**Data sources:**
- [ISO-NE Webservices API](https://webservices.iso-ne.com) — real-time 5-minute system load
- [Open-Meteo Historical Forecast API](https://open-meteo.com) — archived NWP output for 6 Connecticut weather stations

---

## Model lineage

| Model | Target | Features | Aug RMSE | Bias | Notes |
|-------|--------|----------|----------|------|-------|
| xgb_v1 | `LoadMw` at T | 57 | 627 MW | ~0 | Wrong target — predicts current hour not T+6 |
| xgb_v2 | `LoadMw` at T | 61 | 648 MW | ~0 | Added time encoding + lags. Still wrong target |
| xgb_v3 | `LoadMw.shift(-6)` | 61 | 730 MW | -36 MW | Correct 6h-ahead target. Phase shift fixed |
| **xgb_v4** | `LoadMw.shift(-6)` | **64** | **712 MW** | **0 MW** | + Solar position features |

**The critical bug (V1→V3):** V1 and V2 were trained to predict current-hour demand, then labelled as T+6 predictions. This caused a systematic ±3,000 MW hourly phase shift. Fixed by training on `target_load = LoadMw.shift(-6)`.

**The solar improvement (V3→V4):** EDA revealed solar suppresses demand by 170–418 MW during 10 AM–2 PM ET (duck curve effect). Adding `solar_elev_t6` reduced the 7 AM bias from -416 MW to -240 MW — a 42% improvement.

---

## Feature engineering

64 features across 6 groups, all available at prediction time T:

| Group | Count | Key features |
|-------|-------|-------------|
| Time | 7 | `hour_raw`, `is_peak_hour`, `is_morning_ramp`, `trend` |
| Solar (V4) | 3 | `solar_elev`, `solar_elev_t6`, `solar_gen_proxy_t6` |
| Calendar | 4 | `is_weekend`, `is_major_holiday`, `dawn_temp` |
| Weather (6 stations) | 24 | HDD, CDD, cloud cover per station |
| Demand lags | 10 | `load_lag_6h` through `load_lag_168h` |
| Interactions | 6 | `dawn_temp_x_HDD`, `cloudcover_x_solar_hour` |

**SHAP top 5 (xgb_v4, Aug OOS):**
1. `dawn_temp_x_HDD` — 590 MW impact
2. `solar_elev` — 500 MW
3. `load_lag_6h` — 360 MW
4. `hour_raw` — 270 MW
5. `load_lag_12h` — 250 MW

---

## Repo structure

```
├── pipeline/
│   ├── features.py          # build_features() → 64-feature DataFrame
│   ├── inference.py         # load_model() + predict() via xgb.DMatrix
│   ├── run.py               # end-to-end standalone test
│   └── sources/
│       ├── isone.py         # ISO-NE API fetcher (5-min → hourly)
│       └── open_meteo.py    # Weather fetcher (historical + forecast)
├── dags/
│   └── forecast_dag.py      # Hourly Airflow DAG
├── dashboard/
│   └── dashboard.py         # Streamlit dashboard (5 tabs)
├── db/
│   └── schema.sql           # PostgreSQL schema
├── models/
│   └── registry.yaml        # Active model config (binaries not tracked)
├── scripts/
│   ├── backfill_v1.py       # Historical prediction backfill
│   └── backfill_v2.py       # Updated backfill (note: has lag leakage — see known limitations)
└── config/
    └── local.yaml.example   # Credential template
```

---

## Running locally

**Requirements:** Python 3.11+, PostgreSQL 16, Airflow 3.x

```bash
# Clone and set up environment
git clone https://github.com/YOUR_USERNAME/iso-ne-demand-forecast
cd iso-ne-demand-forecast
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Configure credentials
cp config/local.yaml.example config/local.yaml
# Edit config/local.yaml with your ISO-NE API credentials

# Run a manual prediction
python pipeline/run.py

# Start Airflow
airflow scheduler --daemon
airflow api-server --daemon

# Start dashboard
streamlit run dashboard/dashboard.py
```

---

## Database schema

Four tables in PostgreSQL:

- `latest_observations` — hourly ISO-NE actuals (load MW)
- `feature_store` — engineered features per hour
- `latest_predictions` — one row per target hour, upserted each run
- `prediction_log` — append-only audit log of every prediction made

---

## Known limitations

**May 2026 RMSE (810 MW) is higher than V1 (645 MW):** Expected and honest. V1/V2 were evaluated incorrectly — they predicted current-hour demand, not T+6. May 2026 is also the lowest-demand May on record due to structural demand decline; the model was trained mostly on 2024–2025 data.

**Backfill leakage:** `scripts/backfill_v2.py` builds features on the full dataset. Lag features at row T indirectly see future demand via rolling statistics. True historical evaluation requires a walk-forward approach.

**Solar noon approximation:** `SOLAR_NOON_UTC = 17.0` is hardcoded. True solar noon varies ±15 min seasonally — low impact but noted.

---

## Roadmap

- [ ] Oracle Cloud deployment (24/7, Docker Compose + systemd)
- [ ] Walk-forward evaluation notebook (honest historical eval)
- [ ] Improved solar features (equation-of-time correction, Open-Meteo irradiance)
- [ ] ISO-NE actual solar generation as lag feature
- [ ] Alert system (Slack/email on DAG failure or MAE > 900 MW)
- [ ] Longer horizons (T+1, T+12, T+24)

---

## Dashboard

*Screenshot coming soon — pipeline migrating to Oracle Cloud.*

---

*Data sourced from [ISO-NE](https://www.iso-ne.com) and [Open-Meteo](https://open-meteo.com).*
