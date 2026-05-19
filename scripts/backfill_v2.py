"""
backfill_v2.py

One-time script to generate xgb_v2 predictions for the last 30 days
and upsert them into latest_predictions, replacing xgb_v1 predictions.

Run from ~/demand_hourly:
    python backfill_v2.py [--days 30] [--dry-run]
"""

import argparse
import logging
import sys
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import numpy as np
import psycopg2
import xgboost as xgb
import joblib
import pickle
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

DB_CONFIG = {
    "host":     os.getenv("DB_HOST",     "172.20.16.1"),
    "port":     int(os.getenv("DB_PORT", "5432")),
    "dbname":   os.getenv("DB_NAME",     "energy_forecast"),
    "user":     os.getenv("DB_USER",     "postgres"),
    "password": os.getenv("DB_PASSWORD", "postgres"),
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--days",    type=int, default=30,   help="Days to backfill (default 30)")
    p.add_argument("--dry-run", action="store_true",    help="Print predictions without writing to DB")
    p.add_argument("--history-hours", type=int, default=400, help="Hours of demand history to fetch")
    return p.parse_args()


def load_model_bundle():
    registry_path = PROJECT_ROOT / "models" / "registry.yaml"
    with open(registry_path) as f:
        registry = yaml.safe_load(f)

    model_id  = registry["active_model"]
    model_cfg = registry["models"][model_id]
    model_dir = PROJECT_ROOT / Path(model_cfg["weights"]).parent

    booster  = joblib.load(model_dir / "model.joblib")
    with open(model_dir / "features.pkl", "rb") as f:
        features = pickle.load(f)

    logger.info("Loaded model: %s | %d features", model_id, len(features))
    return {"booster": booster, "features": features, "model_id": model_id}


def fetch_demand_history(hours: int) -> pd.DataFrame:
    from pipeline.sources.isone import ISONESource
    from datetime import timezone
    source   = ISONESource()
    end_dt   = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(hours=hours)
    df = source.fetch_historical(start_dt=start_dt, end_dt=end_dt)
    df["target_dt"] = pd.to_datetime(df["target_dt"], utc=True).dt.floor("h")
    df = df.groupby("target_dt")["LoadMw"].mean().reset_index()
    logger.info("Demand history: %d rows | %s → %s",
                len(df), df["target_dt"].min().date(), df["target_dt"].max().date())
    return df


def fetch_weather_history(hours: int) -> pd.DataFrame:
    from pipeline.sources.open_meteo import OpenMeteoSource
    source = OpenMeteoSource()
    df = source.fetch_for_inference(horizon_hours=6, history_hours=hours)
    logger.info("Weather history: %d rows", len(df))
    return df


def build_all_features(df_demand: pd.DataFrame, df_weather: pd.DataFrame) -> pd.DataFrame:
    from pipeline.features import build_features

    df_merged = pd.merge(df_demand, df_weather, on="target_dt", how="inner")
    df_merged = df_merged.sort_values("target_dt").reset_index(drop=True)
    logger.info("Merged: %d rows", len(df_merged))

    df_features = build_features(df_merged)
    df_valid    = df_features[df_features["is_valid"]].copy()
    logger.info("Valid feature rows: %d / %d", len(df_valid), len(df_features))
    return df_valid


def generate_predictions(
    df_features: pd.DataFrame,
    bundle: dict,
    start_dt: pd.Timestamp,
    end_dt: pd.Timestamp,
) -> pd.DataFrame:
    features   = bundle["features"]
    booster    = bundle["booster"]
    model_id   = bundle["model_id"]

    # Filter to backfill window
    mask = (df_features["target_dt"] >= start_dt) & (df_features["target_dt"] <= end_dt)
    df_window = df_features[mask].copy()

    if df_window.empty:
        logger.warning("No feature rows in window %s → %s", start_dt, end_dt)
        return pd.DataFrame()

    # Align features
    avail   = [f for f in features if f in df_window.columns]
    missing = [f for f in features if f not in df_window.columns]
    if missing:
        logger.warning("Filling %d missing features with 0: %s", len(missing), missing)
        for f in missing:
            df_window[f] = 0.0

    X     = df_window[features]
    preds = booster.predict(xgb.DMatrix(X))

    # Shift target_dt forward by 6h — features at T predict demand at T+6
    df_preds = pd.DataFrame({
        "target_dt":     pd.to_datetime(df_window["target_dt"].values) + pd.Timedelta(hours=6),
        "prediction_mw": np.round(preds, 1),
        "model_id":      model_id,
        "predicted_at":  pd.to_datetime(df_window["target_dt"].values),  # when prediction was "made"
    })

    logger.info("Generated %d predictions | range: %.0f – %.0f MW",
                len(df_preds), preds.min(), preds.max())
    return df_preds


def upsert_predictions(df_preds: pd.DataFrame, dry_run: bool = False) -> int:
    if dry_run:
        logger.info("[DRY RUN] Would upsert %d rows", len(df_preds))
        print(df_preds.head(5).to_string())
        return 0

    conn = psycopg2.connect(**DB_CONFIG)
    cur  = conn.cursor()

    upserted = 0
    for _, row in df_preds.iterrows():
        try:
            cur.execute("""
                INSERT INTO latest_predictions
                    (target_dt, prediction_mw, model_id, predicted_at, updated_at)
                VALUES (%s, %s, %s, %s, NOW())
                ON CONFLICT (target_dt) DO UPDATE SET
                    prediction_mw = EXCLUDED.prediction_mw,
                    model_id      = EXCLUDED.model_id,
                    predicted_at  = EXCLUDED.predicted_at,
                    updated_at    = NOW()
            """, (
                row["target_dt"],
                float(row["prediction_mw"]),
                row["model_id"],
                row["predicted_at"],
            ))
            upserted += 1
        except Exception as e:
            logger.warning("Upsert failed for %s: %s", row["target_dt"], e)

    conn.commit()
    cur.close()
    conn.close()
    logger.info("Upserted %d predictions to latest_predictions", upserted)
    return upserted


def backfill_actuals(dry_run: bool = False) -> int:
    """Match existing actuals to new v2 predictions."""
    if dry_run:
        return 0
    conn = psycopg2.connect(**DB_CONFIG)
    cur  = conn.cursor()
    cur.execute("""
        UPDATE latest_predictions lp
        SET actual_demand  = lo.load_mw,
            error_mw       = lp.prediction_mw - lo.load_mw,
            abs_error_mw   = ABS(lp.prediction_mw - lo.load_mw),
            pct_error      = ROUND(((lp.prediction_mw - lo.load_mw) / lo.load_mw * 100)::numeric, 4),
            backfilled_at  = NOW()
        FROM latest_observations lo
        WHERE lo.target_dt = lp.target_dt
          AND lo.load_mw IS NOT NULL
          AND lp.actual_demand IS NULL
          AND lp.model_id = 'xgb_v2'
    """)
    updated = cur.rowcount
    conn.commit()
    cur.close()
    conn.close()
    logger.info("Backfilled actuals for %d rows", updated)
    return updated


def main():
    args = parse_args()

    now      = pd.Timestamp.now(tz="UTC")
    end_dt   = now.floor("h")
    start_dt = end_dt - pd.Timedelta(days=args.days)

    logger.info("Backfill window: %s → %s (%d days)",
                start_dt.date(), end_dt.date(), args.days)
    logger.info("Dry run: %s", args.dry_run)

    # Load model
    bundle = load_model_bundle()

    # Fetch data — need enough history for 168h lags
    history_hours = max(args.history_hours, args.days * 24 + 200)
    logger.info("Fetching %d hours of history...", history_hours)

    df_demand  = fetch_demand_history(history_hours)
    df_weather = fetch_weather_history(history_hours)

    # Build features
    df_features = build_all_features(df_demand, df_weather)

    # Generate predictions for backfill window
    df_preds = generate_predictions(df_features, bundle, start_dt, end_dt)

    if df_preds.empty:
        logger.error("No predictions generated — check data availability")
        sys.exit(1)

    # Upsert
    n = upsert_predictions(df_preds, dry_run=args.dry_run)

    # Backfill actuals
    if not args.dry_run:
        n_actuals = backfill_actuals()
        logger.info("Done: %d predictions upserted | %d actuals matched", n, n_actuals)

        # Summary
        conn = psycopg2.connect(**DB_CONFIG)
        df_summary = pd.read_sql("""
            SELECT model_id, COUNT(*) as n,
                   ROUND(AVG(abs_error_mw)::numeric, 1) as mae,
                   ROUND(AVG(pct_error)::numeric, 3)    as mape
            FROM latest_predictions
            WHERE actual_demand IS NOT NULL
            GROUP BY model_id ORDER BY model_id
        """, conn)
        conn.close()
        print("\n=== DB Summary ===")
        print(df_summary.to_string(index=False))
    else:
        logger.info("[DRY RUN] Complete — %d rows would be written", len(df_preds))


if __name__ == "__main__":
    main()
