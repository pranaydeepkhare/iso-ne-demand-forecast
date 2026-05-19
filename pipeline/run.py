"""
pipeline/run.py

End-to-end standalone script: fetch → features → predict → print.

Usage
-----
    python pipeline/run.py

Prints a 6H-ahead load forecast for the current hour (ISO-NE New England).

This script is the integration test before wiring into Airflow.
All four pipeline modules are exercised in sequence:
    1. ISONESource     — fetch last 90 hours of hourly demand
    2. OpenMeteoSource — fetch weather (historical + forecast window)
    3. build_features  — compute 57-feature DataFrame
    4. load_model      — load XGBoost v1 from models/registry.yaml
    5. predict         — run inference on the latest valid row
    6. print summary

Exit codes
----------
    0 — success, prediction printed
    1 — any fetch / feature / model error (full traceback logged)
"""

from __future__ import annotations

import logging
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

# ── Logging setup ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("pipeline.run")

# Add project root to path so `pipeline.*` imports work when run directly
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.sources.isone     import ISONESource
from pipeline.sources.open_meteo import OpenMeteoSource
from pipeline.features          import build_features
from pipeline.inference         import load_model, predict_current_hour


# ── Configuration ──────────────────────────────────────────────────────────────
DEMAND_HISTORY_HOURS  = 210   # enough for load_lag_168h (7d) + rolling windows
WEATHER_HISTORY_HOURS = 210    # 4 days for rolling 3-day HDD/CDD
HORIZON_HOURS         = 6     # 6H-ahead forecast
REGISTRY_PATH         = ROOT / "models" / "registry.yaml"


def main() -> None:
    now_utc = datetime.now(timezone.utc)
    print()
    print("=" * 65)
    print("  ISO-NE Energy Demand Forecast — 6H-Ahead")
    print(f"  Prediction time : {now_utc.strftime('%Y-%m-%d %H:%M UTC')}")
    target_str = now_utc.replace(minute=0, second=0, microsecond=0).isoformat()
    print(f"  Target hour     : {target_str} + 6h")
    print("=" * 65)

    # ── Step 1: Fetch ISO-NE demand ────────────────────────────────────────────
    logger.info("Step 1/5 — Fetching ISO-NE demand history (%d hours) ...", DEMAND_HISTORY_HOURS)
    try:
        isone = ISONESource()
        df_demand = isone.fetch_demand(hours=DEMAND_HISTORY_HOURS)
        logger.info(
            "  ISO-NE: %d hourly rows | Latest: %s | %.0f MW",
            len(df_demand),
            df_demand["target_dt"].max(),
            df_demand["LoadMw"].iloc[-1],
        )
    except Exception:
        logger.error("ISO-NE fetch failed:\n%s", traceback.format_exc())
        sys.exit(1)

    # ── Step 2: Fetch weather ──────────────────────────────────────────────────
    logger.info("Step 2/5 — Fetching Open-Meteo weather (historical + forecast) ...")
    try:
        meteo = OpenMeteoSource()
        df_weather = meteo.fetch_for_inference(
            horizon_hours=HORIZON_HOURS,
            history_hours=WEATHER_HISTORY_HOURS,
        )
        logger.info(
            "  Weather: %d hourly rows | Stations: BDL HVN BDR HFD GON OXC | "
            "Latest: %s",
            len(df_weather),
            df_weather["target_dt"].max(),
        )
    except Exception:
        logger.error("Open-Meteo fetch failed:\n%s", traceback.format_exc())
        sys.exit(1)

    # ── Step 3: Merge demand + weather ────────────────────────────────────────
    logger.info("Step 3/5 — Merging demand + weather on target_dt ...")
    df_merged = pd.merge(df_demand, df_weather, on="target_dt", how="inner")
    if df_merged.empty:
        logger.error(
            "Merge produced 0 rows. "
            "Demand range: %s — %s | Weather range: %s — %s",
            df_demand["target_dt"].min(), df_demand["target_dt"].max(),
            df_weather["target_dt"].min(), df_weather["target_dt"].max(),
        )
        sys.exit(1)
    logger.info("  Merged: %d rows", len(df_merged))

    # ── Step 4: Build features ─────────────────────────────────────────────────
    logger.info("Step 4/5 — Building features ...")
    try:
        df_features = build_features(df_merged)
        valid_rows  = df_features["is_valid"].sum()
        logger.info(
            "  Features: %d rows | %d valid | Latest valid: %s",
            len(df_features),
            valid_rows,
            df_features[df_features["is_valid"]]["target_dt"].max(),
        )
        if valid_rows == 0:
            logger.error("No valid feature rows — cannot run inference")
            sys.exit(1)
    except Exception:
        logger.error("Feature engineering failed:\n%s", traceback.format_exc())
        sys.exit(1)

    # Filter to valid rows only
    df_valid = df_features[df_features["is_valid"]].copy()

    # ── Step 5: Load model + predict ──────────────────────────────────────────
    logger.info("Step 5/5 — Loading model and running inference ...")
    try:
        model_bundle = load_model(REGISTRY_PATH)
        result       = predict_current_hour(df_valid, model_bundle)
    except Exception:
        logger.error("Inference failed:\n%s", traceback.format_exc())
        sys.exit(1)

    # ── Output ─────────────────────────────────────────────────────────────────
    target_dt    = result["target_dt"]
    prediction   = result["prediction_mw"]
    model_id     = result["model_id"]

    # Target hour is 6H ahead of the latest feature row's target_dt
    # (target_dt in the feature store already IS the forecast target)
    target_plus6 = pd.Timestamp(target_dt) + pd.Timedelta(hours=HORIZON_HOURS)

    print()
    print("  ┌─────────────────────────────────────────────────────────┐")
    print(f"  │  Forecast target : {target_plus6.strftime('%Y-%m-%d %H:00 UTC'):<39}│")
    print(f"  │  Predicted load  : {prediction:>9,.1f} MW{' ' * 29}│")
    print(f"  │  Model           : {model_id:<40}│")
    print(f"  │  Feature row     : {str(target_dt):<40}│")
    print("  └─────────────────────────────────────────────────────────┘")
    print()

    # Context: last known load
    last_known_mw = df_demand["LoadMw"].iloc[-1]
    delta_mw      = prediction - last_known_mw
    direction     = "↑" if delta_mw > 0 else "↓"
    print(
        f"  Last known load   : {last_known_mw:>9,.1f} MW  "
        f"({direction} {abs(delta_mw):,.0f} MW vs prediction)"
    )
    print()


if __name__ == "__main__":
    main()
