"""
dags/forecast_dag.py

Hourly energy demand forecasting DAG — ISO-NE New England.
XGBoost v1 · 6H-ahead · 4 task groups · PostgreSQL backend

Schedule: @hourly (runs at minute 0 of every hour)

Task Groups
-----------
  ingest            → fetch ISO-NE demand + Open-Meteo weather, validate, log
  backfill_actuals  → match predictions to actuals, compute errors
  engineer_features → recompute features for rows affected by new observations
  run_inference     → load model, predict, write to DB

Dependencies
------------
  ingest >> backfill_actuals >> engineer_features >> run_inference

Setup
-----
  pip install apache-airflow psycopg2-binary
  airflow db init
  airflow users create --username admin --password admin --role Admin \
      --firstname A --lastname B --email a@b.com
  airflow connections add energy_forecast_pg \
      --conn-type postgres \
      --host localhost --port 5432 \
      --login postgres --password postgres \
      --schema energy_forecast
  airflow dags trigger forecast_dag
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.providers.postgres.hooks.postgres import PostgresHook

# ── Constants ──────────────────────────────────────────────────────────────────
PROJECT_ROOT   = Path(__file__).resolve().parents[1]
CONN_ID        = "energy_forecast_pg"
MODEL_REGISTRY = PROJECT_ROOT / "models" / "registry.yaml"

DEMAND_HISTORY_HOURS  = 210
WEATHER_HISTORY_HOURS = 210
HORIZON_HOURS         = 6
MW_MIN, MW_MAX        = 5_000, 30_000

logger = logging.getLogger(__name__)

# ── DAG definition ─────────────────────────────────────────────────────────────
default_args = {
    "owner":            "pranay",
    "retries":          2,
    "retry_delay":      timedelta(minutes=5),
    "email_on_failure": False,
    "email_on_retry":   False,
}

with DAG(
    dag_id="forecast_dag",
    description="ISO-NE 6H-ahead load forecasting — hourly",
    schedule="0 * * * *",          # every hour at minute 0
    start_date=datetime(2026, 5, 17, tzinfo=timezone.utc),
    catchup=False,
    default_args=default_args,
    tags=["energy", "forecasting", "iso-ne"],
    doc_md=__doc__,
) as dag:

    # =========================================================================
    # TASK GROUP 1 — ingest
    # =========================================================================

    def fetch_isone_demand(**ctx) -> dict:
        """
        Pull latest ISO-NE 5-min demand, aggregate to hourly, validate,
        upsert into latest_observations, log to raw_ingest_log.
        """
        import sys
        sys.path.insert(0, str(PROJECT_ROOT))
        from pipeline.sources.isone import ISONESource

        ingest_id = str(uuid.uuid4())
        source    = ISONESource(config_path=str(PROJECT_ROOT / "config" / "local.yaml"))

        df = source.fetch_demand(hours=DEMAND_HISTORY_HOURS)
        rows_fetched = len(df)

        # Range validation
        invalid = df[(df["LoadMw"] < MW_MIN) | (df["LoadMw"] > MW_MAX)]
        rows_invalid = len(invalid)
        rows_valid   = rows_fetched - rows_invalid
        status = "warn" if rows_invalid > 0 else "ok"
        notes  = f"{rows_invalid} rows outside [{MW_MIN}, {MW_MAX}] MW" if rows_invalid else None

        pg = PostgresHook(postgres_conn_id=CONN_ID)

        # Log ingest
        pg.run("""
            INSERT INTO raw_ingest_log
                (ingest_id, source, fetch_start_dt, fetch_end_dt,
                 rows_fetched, rows_valid, rows_invalid, status, notes, dag_run_id, task_id)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """, parameters=(
            ingest_id, "isone",
            df["target_dt"].min(), df["target_dt"].max(),
            rows_fetched, rows_valid, rows_invalid,
            status, notes,
            ctx["run_id"], ctx["task"].task_id,
        ))

        # Upsert observations
        for _, row in df.iterrows():
            pg.run("""
                INSERT INTO latest_observations (target_dt, load_mw, load_source, updated_at)
                VALUES (%s, %s, %s, NOW())
                ON CONFLICT (target_dt) DO UPDATE SET
                    load_mw     = EXCLUDED.load_mw,
                    load_source = EXCLUDED.load_source,
                    updated_at  = NOW()
            """, parameters=(row["target_dt"], row["LoadMw"], "isone_realtime"))

        logger.info("ISO-NE ingest: %d rows upserted | ingest_id=%s", rows_valid, ingest_id)
        return {"ingest_id": ingest_id, "rows": rows_valid}


    def fetch_openmeteo_weather(**ctx) -> dict:
        """
        Pull Open-Meteo weather (historical + forecast), upsert into
        latest_observations, log to raw_ingest_log.
        """
        import sys
        sys.path.insert(0, str(PROJECT_ROOT))
        from pipeline.sources.open_meteo import OpenMeteoSource

        ingest_id = str(uuid.uuid4())
        source    = OpenMeteoSource()

        df = source.fetch_for_inference(
            horizon_hours=HORIZON_HOURS,
            history_hours=WEATHER_HISTORY_HOURS,
        )
        rows_fetched = len(df)

        pg = PostgresHook(postgres_conn_id=CONN_ID)

        # Log ingest
        pg.run("""
            INSERT INTO raw_ingest_log
                (ingest_id, source, fetch_start_dt, fetch_end_dt,
                 rows_fetched, rows_valid, rows_invalid, status, dag_run_id, task_id)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """, parameters=(
            ingest_id, "openmeteo",
            df["target_dt"].min(), df["target_dt"].max(),
            rows_fetched, rows_fetched, 0, "ok",
            ctx["run_id"], ctx["task"].task_id,
        ))

        # Upsert weather columns into latest_observations
        station_col_map = {
            "BDL": ("temp_BDL", "cloudcover_BDL", "windspeed_BDL", "winddir_BDL"),
            "HVN": ("temp_HVN", "cloudcover_HVN", "windspeed_HVN", "winddir_HVN"),
            "BDR": ("temp_BDR", "cloudcover_BDR", "windspeed_BDR", "winddir_BDR"),
            "HFD": ("temp_HFD", "cloudcover_HFD", "windspeed_HFD", "winddir_HFD"),
            "GON": ("temp_GON", "cloudcover_GON", "windspeed_GON", "winddir_GON"),
            "OXC": ("temp_OXC", "cloudcover_OXC", "windspeed_OXC", "winddir_OXC"),
        }

        for _, row in df.iterrows():
            params = [row["target_dt"]]
            set_clauses = []
            for station, (tc, cc, ws, wd) in station_col_map.items():
                for src_col, db_col in [
                    (f"temperature_2m_{station}", tc),
                    (f"cloudcover_{station}",     cc),
                    (f"windspeed_10m_{station}",  ws),
                    (f"winddirection_10m_{station}", wd),
                ]:
                    val = row.get(src_col)
                    set_clauses.append(f"{db_col} = %s")
                    params.append(None if val != val else float(val))  # NaN → None

            pg.run(f"""
                INSERT INTO latest_observations (target_dt, updated_at)
                VALUES (%s, NOW())
                ON CONFLICT (target_dt) DO UPDATE SET
                    {", ".join(set_clauses)},
                    updated_at = NOW()
            """, parameters=params)

        logger.info("Open-Meteo ingest: %d rows upserted | ingest_id=%s", rows_fetched, ingest_id)
        return {"ingest_id": ingest_id, "rows": rows_fetched}


    def validate_raw_rows(**ctx) -> None:
        """Check for nulls, range violations, and gaps in latest_observations."""
        pg   = PostgresHook(postgres_conn_id=CONN_ID)
        conn = pg.get_conn()
        cur  = conn.cursor()

        # Null check on recent demand
        cur.execute("""
            SELECT COUNT(*) FROM latest_observations
            WHERE load_mw IS NULL
              AND target_dt >= NOW() - INTERVAL '48 hours'
        """)
        null_count = cur.fetchone()[0]
        if null_count > 6:
            logger.warning("validate_raw_rows: %d null load_mw rows in last 48h", null_count)

        # Range check
        cur.execute("""
            SELECT COUNT(*) FROM latest_observations
            WHERE load_mw IS NOT NULL
              AND (load_mw < %s OR load_mw > %s)
              AND target_dt >= NOW() - INTERVAL '48 hours'
        """, (MW_MIN, MW_MAX))
        range_violations = cur.fetchone()[0]
        if range_violations:
            logger.warning("validate_raw_rows: %d out-of-range MW readings", range_violations)

        cur.close()
        conn.close()
        logger.info("validate_raw_rows: nulls=%d, range_violations=%d", null_count, range_violations)


    def insert_raw_ingest_log(**ctx) -> None:
        """Summary log entry for the full ingest task group."""
        pg = PostgresHook(postgres_conn_id=CONN_ID)
        pg.run("""
            INSERT INTO raw_ingest_log
                (ingest_id, source, fetch_start_dt, fetch_end_dt,
                 rows_fetched, rows_valid, rows_invalid, status, dag_run_id, task_id)
            SELECT
                gen_random_uuid(),
                'ingest_summary',
                NOW() - INTERVAL '210 hours',
                NOW(),
                COUNT(*), COUNT(*), 0, 'ok',
                %s, %s
            FROM latest_observations
            WHERE updated_at >= NOW() - INTERVAL '1 hour'
        """, parameters=(ctx["run_id"], ctx["task"].task_id))


    # =========================================================================
    # TASK GROUP 2 — backfill_actuals
    # =========================================================================

    def fetch_recent_actuals(**ctx) -> dict:
        """
        Pull ISO-NE actuals for the last 90 minutes and match to predictions.
        Actuals become available ~5-10 min after the hour.
        """
        import sys
        sys.path.insert(0, str(PROJECT_ROOT))
        from pipeline.sources.isone import ISONESource

        source = ISONESource(config_path=str(PROJECT_ROOT / "config" / "local.yaml"))
        df = source.fetch_demand(hours=3)   # last 3 hours is plenty

        pg = PostgresHook(postgres_conn_id=CONN_ID)

        # Backfill latest_observations with confirmed actuals
        for _, row in df.iterrows():
            pg.run("""
                UPDATE latest_observations SET
                    load_mw     = %s,
                    load_source = 'isone_actual',
                    updated_at  = NOW()
                WHERE target_dt = %s
            """, parameters=(row["LoadMw"], row["target_dt"]))

        logger.info("fetch_recent_actuals: %d rows updated", len(df))
        return {"rows_updated": len(df)}


    def match_and_backfill(**ctx) -> None:
        """
        Join latest_observations actuals to latest_predictions.
        Recompute error_mw = prediction_mw - actual_demand.
        """
        pg = PostgresHook(postgres_conn_id=CONN_ID)
        pg.run("""
            UPDATE latest_predictions lp SET
                actual_demand = lo.load_mw,
                backfilled_at = NOW(),
                error_mw      = lp.prediction_mw - lo.load_mw,
                abs_error_mw  = ABS(lp.prediction_mw - lo.load_mw),
                pct_error     = ABS(lp.prediction_mw - lo.load_mw)
                                / NULLIF(lo.load_mw, 0) * 100,
                updated_at    = NOW()
            FROM latest_observations lo
            WHERE lp.target_dt = lo.target_dt
              AND lo.load_mw IS NOT NULL
              AND lp.actual_demand IS NULL
              AND lp.target_dt >= NOW() - INTERVAL '24 hours'
        """)
        logger.info("match_and_backfill: predictions updated with actuals")


    # =========================================================================
    # TASK GROUP 3 — engineer_features
    # =========================================================================

    def recompute_features(**ctx) -> dict:
        """
        Fetch merged demand + weather from DB, rebuild all 57 features,
        upsert into feature_store.
        """
        import sys
        import pandas as pd
        sys.path.insert(0, str(PROJECT_ROOT))
        from pipeline.features import build_features

        pg   = PostgresHook(postgres_conn_id=CONN_ID)
        conn = pg.get_conn()

        # Pull recent observations (need 210h for lag_168h + rolling windows)
        df_obs = pd.read_sql("""
            SELECT
                target_dt,
                load_mw         AS "LoadMw",
                temp_BDL        AS "temperature_2m_BDL",
                temp_HVN        AS "temperature_2m_HVN",
                temp_BDR        AS "temperature_2m_BDR",
                temp_HFD        AS "temperature_2m_HFD",
                temp_GON        AS "temperature_2m_GON",
                temp_OXC        AS "temperature_2m_OXC",
                cloudcover_BDL,
                cloudcover_HVN,
                cloudcover_BDR,
                cloudcover_HFD,
                cloudcover_GON,
                cloudcover_OXC,
                windspeed_BDL   AS "windspeed_10m_BDL",
                windspeed_HVN   AS "windspeed_10m_HVN",
                windspeed_BDR   AS "windspeed_10m_BDR",
                windspeed_HFD   AS "windspeed_10m_HFD",
                windspeed_GON   AS "windspeed_10m_GON",
                windspeed_OXC   AS "windspeed_10m_OXC",
                winddir_BDL     AS "winddirection_10m_BDL",
                winddir_HVN     AS "winddirection_10m_HVN",
                winddir_BDR     AS "winddirection_10m_BDR",
                winddir_HFD     AS "winddirection_10m_HFD",
                winddir_GON     AS "winddirection_10m_GON",
                winddir_OXC     AS "winddirection_10m_OXC"
            FROM latest_observations
            WHERE target_dt >= NOW() - INTERVAL '210 hours'
              AND load_mw IS NOT NULL
            ORDER BY target_dt
        """, conn)
        conn.close()

        if df_obs.empty:
            logger.warning("recompute_features: no observations found — skipping")
            return {"rows": 0}

        df_features = build_features(df_obs)
        valid_rows  = df_features[df_features["is_valid"]]

        # Upsert into feature_store
        pg2 = PostgresHook(postgres_conn_id=CONN_ID)
        for _, row in valid_rows.iterrows():
            pg2.run("""
                INSERT INTO feature_store (
                    target_dt, computed_at, feature_version, is_valid, nan_count,
                    hour_sin, hour_cos, dow_sin, dow_cos, month_sin, month_cos, trend,
                    is_weekend, is_major_holiday, is_minor_holiday, dawn_temp,
                    "HDD_BDL", "HDD_HVN", "HDD_BDR", "HDD_HFD", "HDD_GON", "HDD_OXC",
                    "CDD_BDL", "CDD_HVN", "CDD_BDR", "CDD_HFD", "CDD_GON", "CDD_OXC",
                    cloudcover_BDL, cloudcover_HVN, cloudcover_BDR,
                    cloudcover_HFD, cloudcover_GON, cloudcover_OXC,
                    rolling_3d_HDD, rolling_3d_CDD,
                    consecutive_cold_days, consecutive_warm_days,
                    load_lag_6h, load_lag_7h, load_lag_8h, load_lag_12h,
                    load_lag_24h, load_lag_48h, load_lag_168h,
                    hour_x_HDD, hour_x_CDD, weekend_x_hour,
                    cloudcover_x_hour, cloudcover_x_solar_hour
                ) VALUES (
                    %s, NOW(), 'v1', %s, %s,
                    %s, %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s,
                    %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s,
                    %s, %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s
                )
                ON CONFLICT (target_dt) DO UPDATE SET
                    computed_at   = NOW(),
                    is_valid      = EXCLUDED.is_valid,
                    nan_count     = EXCLUDED.nan_count,
                    hour_sin      = EXCLUDED.hour_sin,
                    load_lag_168h = EXCLUDED.load_lag_168h,
                    load_lag_24h  = EXCLUDED.load_lag_24h,
                    load_lag_6h   = EXCLUDED.load_lag_6h
            """, parameters=(
                row["target_dt"], row["is_valid"],
                int(row[["hour_sin","hour_cos","dow_sin","dow_cos",
                          "month_sin","month_cos","trend","is_weekend",
                          "is_major_holiday","is_minor_holiday"]].isna().sum()),
                row.get("hour_sin"), row.get("hour_cos"),
                row.get("dow_sin"), row.get("dow_cos"),
                row.get("month_sin"), row.get("month_cos"), row.get("trend"),
                row.get("is_weekend"), row.get("is_major_holiday"),
                row.get("is_minor_holiday"), row.get("dawn_temp"),
                row.get("HDD_BDL"), row.get("HDD_HVN"), row.get("HDD_BDR"),
                row.get("HDD_HFD"), row.get("HDD_GON"), row.get("HDD_OXC"),
                row.get("CDD_BDL"), row.get("CDD_HVN"), row.get("CDD_BDR"),
                row.get("CDD_HFD"), row.get("CDD_GON"), row.get("CDD_OXC"),
                row.get("cloudcover_BDL"), row.get("cloudcover_HVN"),
                row.get("cloudcover_BDR"), row.get("cloudcover_HFD"),
                row.get("cloudcover_GON"), row.get("cloudcover_OXC"),
                row.get("rolling_3d_HDD"), row.get("rolling_3d_CDD"),
                row.get("consecutive_cold_days"), row.get("consecutive_warm_days"),
                row.get("load_lag_6h"), row.get("load_lag_7h"), row.get("load_lag_8h"),
                row.get("load_lag_12h"), row.get("load_lag_24h"), row.get("load_lag_48h"),
                row.get("load_lag_168h"),
                row.get("hour_x_HDD"), row.get("hour_x_CDD"), row.get("weekend_x_hour"),
                row.get("cloudcover_x_hour"), row.get("cloudcover_x_solar_hour"),
            ))

        logger.info("recompute_features: %d valid rows upserted to feature_store", len(valid_rows))
        return {"rows": len(valid_rows)}


    # =========================================================================
    # TASK GROUP 4 — run_inference
    # =========================================================================

    def run_inference(**ctx) -> dict:
        """
        Load XGBoost v1, fetch latest valid feature row from feature_store,
        run prediction, write to prediction_log and latest_predictions.
        """
        import sys
        import pandas as pd
        sys.path.insert(0, str(PROJECT_ROOT))
        from pipeline.inference import load_model, predict_current_hour

        pg   = PostgresHook(postgres_conn_id=CONN_ID)
        conn = pg.get_conn()

        # Fetch feature rows from DB
        df_features = pd.read_sql("""
            SELECT * FROM feature_store
            WHERE is_valid = TRUE
              AND target_dt >= NOW() - INTERVAL '210 hours'
            ORDER BY target_dt
        """, conn)
        conn.close()

        if df_features.empty:
            logger.error("run_inference: no valid feature rows in feature_store")
            raise ValueError("No valid features available for inference")

        # Load model and predict
        model_bundle = load_model(MODEL_REGISTRY)
        result       = predict_current_hour(df_features, model_bundle)

        prediction_id = str(uuid.uuid4())
        target_dt     = result["target_dt"]
        prediction_mw = result["prediction_mw"]
        model_id      = result["model_id"]
        predicted_at  = datetime.now(timezone.utc)

        # Append to prediction_log
        pg.run("""
            INSERT INTO prediction_log
                (prediction_id, predicted_at, target_dt, horizon_hours,
                 prediction_mw, model_id, feature_version, dag_run_id, task_id)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        """, parameters=(
            prediction_id, predicted_at, target_dt, HORIZON_HOURS,
            prediction_mw, model_id, "v1",
            ctx["run_id"], ctx["task"].task_id,
        ))

        # Upsert latest_predictions
        pg.run("""
            INSERT INTO latest_predictions
                (target_dt, prediction_mw, predicted_at, model_id, prediction_id, updated_at)
            VALUES (%s, %s, %s, %s, %s, NOW())
            ON CONFLICT (target_dt) DO UPDATE SET
                prediction_mw = EXCLUDED.prediction_mw,
                predicted_at  = EXCLUDED.predicted_at,
                model_id      = EXCLUDED.model_id,
                prediction_id = EXCLUDED.prediction_id,
                updated_at    = NOW()
        """, parameters=(target_dt, prediction_mw, predicted_at, model_id, prediction_id))

        logger.info(
            "run_inference: %.0f MW predicted for %s | model=%s | prediction_id=%s",
            prediction_mw, target_dt, model_id, prediction_id,
        )
        return {"prediction_mw": prediction_mw, "target_dt": str(target_dt)}


    # =========================================================================
    # Wire up tasks
    # =========================================================================

    t_fetch_demand   = PythonOperator(task_id="fetch_isone_demand",     python_callable=fetch_isone_demand)
    t_fetch_weather  = PythonOperator(task_id="fetch_openmeteo_weather", python_callable=fetch_openmeteo_weather)
    t_validate       = PythonOperator(task_id="validate_raw_rows",       python_callable=validate_raw_rows)
    t_ingest_log     = PythonOperator(task_id="insert_raw_ingest_log",   python_callable=insert_raw_ingest_log)

    t_fetch_actuals  = PythonOperator(task_id="fetch_recent_actuals",    python_callable=fetch_recent_actuals)
    t_backfill       = PythonOperator(task_id="match_and_backfill",      python_callable=match_and_backfill)

    t_features       = PythonOperator(task_id="recompute_features",      python_callable=recompute_features)

    t_inference      = PythonOperator(task_id="run_inference",           python_callable=run_inference)

    # ── Dependencies ───────────────────────────────────────────────────────────
    #
    #  fetch_demand  ──┐
    #                  ├── validate ── ingest_log ──┐
    #  fetch_weather ──┘                            │
    #                                               ▼
    #                               fetch_actuals ── backfill
    #                                               │
    #                                               ▼
    #                                        recompute_features
    #                                               │
    #                                               ▼
    #                                         run_inference

    [t_fetch_demand, t_fetch_weather] >> t_validate >> t_ingest_log
    t_ingest_log >> t_fetch_actuals >> t_backfill
    t_backfill >> t_features >> t_inference
