-- =============================================================================
-- Energy Demand Forecasting — PostgreSQL Schema
-- ISO-NE New England · XGBoost v1 Pipeline
-- =============================================================================
--
-- Table flow:
--   raw_ingest_log      ← append-only, never updated
--           ↓
--   latest_observations ← upsert on target_dt
--           ↓
--   feature_store       ← upsert on target_dt, 57 feature columns
--           ↓
--   prediction_log      ← append-only, every inference run
--           ↓
--   latest_predictions  ← upsert on target_dt
--                          actual_demand backfilled by Task Group 2
--                          error_mw = prediction_mw - actual_demand
--
-- Run order: execute this file once to initialize.
--   psql -U postgres -d energy_forecast -f db/schema.sql
-- =============================================================================

-- Create database (run separately as superuser if needed):
-- CREATE DATABASE energy_forecast;
-- \c energy_forecast

-- Enable useful extensions
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- =============================================================================
-- TABLE 1: raw_ingest_log
-- Append-only audit trail. Every fetch run logged, never updated.
-- =============================================================================
CREATE TABLE IF NOT EXISTS raw_ingest_log (
    id              BIGSERIAL       PRIMARY KEY,
    ingest_id       UUID            NOT NULL DEFAULT uuid_generate_v4(),
    ingested_at     TIMESTAMPTZ     NOT NULL DEFAULT NOW(),

    -- Source metadata
    source          VARCHAR(50)     NOT NULL,   -- 'isone' | 'openmeteo_archive' | 'openmeteo_forecast'
    fetch_start_dt  TIMESTAMPTZ     NOT NULL,   -- window start requested
    fetch_end_dt    TIMESTAMPTZ     NOT NULL,   -- window end requested

    -- Result metadata
    rows_fetched    INTEGER         NOT NULL,
    rows_valid      INTEGER         NOT NULL,
    rows_invalid    INTEGER         NOT NULL DEFAULT 0,

    -- Validation outcome
    status          VARCHAR(20)     NOT NULL DEFAULT 'ok',  -- 'ok' | 'warn' | 'error'
    notes           TEXT,                       -- null check / range check details

    -- DAG context
    dag_run_id      VARCHAR(200),               -- Airflow dag_run_id (null if run manually)
    task_id         VARCHAR(200)                -- Airflow task_id
);

CREATE INDEX IF NOT EXISTS idx_raw_ingest_log_ingested_at
    ON raw_ingest_log (ingested_at DESC);
CREATE INDEX IF NOT EXISTS idx_raw_ingest_log_source
    ON raw_ingest_log (source, ingested_at DESC);

COMMENT ON TABLE raw_ingest_log IS
    'Append-only audit trail of every data fetch. Never updated after insert.';


-- =============================================================================
-- TABLE 2: latest_observations
-- One row per target_dt. Upserted on every ingest run.
-- Holds the most recent known actual demand + weather for each hour.
-- =============================================================================
CREATE TABLE IF NOT EXISTS latest_observations (
    target_dt       TIMESTAMPTZ     PRIMARY KEY,    -- the hour this row describes
    updated_at      TIMESTAMPTZ     NOT NULL DEFAULT NOW(),

    -- Demand (ISO-NE)
    load_mw         NUMERIC(10, 2),                 -- actual hourly mean MW; null until backfilled
    load_source     VARCHAR(50),                    -- 'isone_realtime' | 'isone_actual'

    -- Weather averages across 6 CT stations
    temp_avg_c      NUMERIC(6, 2),                  -- mean temperature (°C)
    cloudcover_avg  NUMERIC(6, 2),                  -- mean cloud cover (%)
    windspeed_avg   NUMERIC(6, 2),                  -- mean wind speed (m/s)

    -- Per-station temperature (°C) — used for HDD/CDD recomputation
    temp_BDL        NUMERIC(6, 2),
    temp_HVN        NUMERIC(6, 2),
    temp_BDR        NUMERIC(6, 2),
    temp_HFD        NUMERIC(6, 2),
    temp_GON        NUMERIC(6, 2),
    temp_OXC        NUMERIC(6, 2),

    -- Per-station cloud cover (%)
    cloudcover_BDL  NUMERIC(6, 2),
    cloudcover_HVN  NUMERIC(6, 2),
    cloudcover_BDR  NUMERIC(6, 2),
    cloudcover_HFD  NUMERIC(6, 2),
    cloudcover_GON  NUMERIC(6, 2),
    cloudcover_OXC  NUMERIC(6, 2),

    -- Per-station wind speed
    windspeed_BDL   NUMERIC(6, 2),
    windspeed_HVN   NUMERIC(6, 2),
    windspeed_BDR   NUMERIC(6, 2),
    windspeed_HFD   NUMERIC(6, 2),
    windspeed_GON   NUMERIC(6, 2),
    windspeed_OXC   NUMERIC(6, 2),

    -- Per-station wind direction (degrees)
    winddir_BDL     NUMERIC(6, 2),
    winddir_HVN     NUMERIC(6, 2),
    winddir_BDR     NUMERIC(6, 2),
    winddir_HFD     NUMERIC(6, 2),
    winddir_GON     NUMERIC(6, 2),
    winddir_OXC     NUMERIC(6, 2),

    -- Data quality
    is_valid        BOOLEAN         NOT NULL DEFAULT TRUE,
    ingest_id       UUID                            -- FK to raw_ingest_log.ingest_id
);

CREATE INDEX IF NOT EXISTS idx_latest_obs_updated_at
    ON latest_observations (updated_at DESC);

COMMENT ON TABLE latest_observations IS
    'One row per hour. Upserted on every ingest. Actual demand backfilled by Task Group 2.';


-- =============================================================================
-- TABLE 3: feature_store
-- One row per target_dt. 57 engineered features, upserted after engineer_features.
-- Mirrors the feature_store.parquet used in training exactly.
-- =============================================================================
CREATE TABLE IF NOT EXISTS feature_store (
    target_dt           TIMESTAMPTZ     PRIMARY KEY,
    computed_at         TIMESTAMPTZ     NOT NULL DEFAULT NOW(),
    feature_version     VARCHAR(20)     NOT NULL DEFAULT 'v1',
    is_valid            BOOLEAN         NOT NULL DEFAULT TRUE,
    nan_count           SMALLINT        NOT NULL DEFAULT 0,

    -- ── Time features ────────────────────────────────────────────────────────
    hour_sin            NUMERIC(10, 6),
    hour_cos            NUMERIC(10, 6),
    dow_sin             NUMERIC(10, 6),
    dow_cos             NUMERIC(10, 6),
    month_sin           NUMERIC(10, 6),
    month_cos           NUMERIC(10, 6),
    trend               NUMERIC(10, 2),

    -- ── Calendar flags ───────────────────────────────────────────────────────
    is_weekend          SMALLINT,
    is_major_holiday    SMALLINT,
    is_minor_holiday    SMALLINT,
    dawn_temp           NUMERIC(8, 4),

    -- ── HDD per station ──────────────────────────────────────────────────────
    "HDD_BDL"           NUMERIC(8, 4),
    "HDD_HVN"           NUMERIC(8, 4),
    "HDD_BDR"           NUMERIC(8, 4),
    "HDD_HFD"           NUMERIC(8, 4),
    "HDD_GON"           NUMERIC(8, 4),
    "HDD_OXC"           NUMERIC(8, 4),

    -- ── CDD per station ──────────────────────────────────────────────────────
    "CDD_BDL"           NUMERIC(8, 4),
    "CDD_HVN"           NUMERIC(8, 4),
    "CDD_BDR"           NUMERIC(8, 4),
    "CDD_HFD"           NUMERIC(8, 4),
    "CDD_GON"           NUMERIC(8, 4),
    "CDD_OXC"           NUMERIC(8, 4),

    -- ── Cloud cover per station (%) ───────────────────────────────────────────
    cloudcover_BDL      NUMERIC(8, 4),
    cloudcover_HVN      NUMERIC(8, 4),
    cloudcover_BDR      NUMERIC(8, 4),
    cloudcover_HFD      NUMERIC(8, 4),
    cloudcover_GON      NUMERIC(8, 4),
    cloudcover_OXC      NUMERIC(8, 4),

    -- ── Wind speed per station ────────────────────────────────────────────────
    windspeed_BDL       NUMERIC(8, 4),
    windspeed_HVN       NUMERIC(8, 4),
    windspeed_BDR       NUMERIC(8, 4),
    windspeed_HFD       NUMERIC(8, 4),
    windspeed_GON       NUMERIC(8, 4),
    windspeed_OXC       NUMERIC(8, 4),

    -- ── Wind direction per station ────────────────────────────────────────────
    winddir_BDL         NUMERIC(8, 4),
    winddir_HVN         NUMERIC(8, 4),
    winddir_BDR         NUMERIC(8, 4),
    winddir_HFD         NUMERIC(8, 4),
    winddir_GON         NUMERIC(8, 4),
    winddir_OXC         NUMERIC(8, 4),

    -- ── Temperature persistence ───────────────────────────────────────────────
    rolling_3d_HDD          NUMERIC(8, 4),
    rolling_3d_CDD          NUMERIC(8, 4),
    consecutive_cold_days   SMALLINT,
    consecutive_warm_days   SMALLINT,

    -- ── Demand lags (MW) ─────────────────────────────────────────────────────
    load_lag_6h         NUMERIC(10, 2),
    load_lag_7h         NUMERIC(10, 2),
    load_lag_8h         NUMERIC(10, 2),
    load_lag_12h        NUMERIC(10, 2),
    load_lag_24h        NUMERIC(10, 2),
    load_lag_48h        NUMERIC(10, 2),
    load_lag_168h       NUMERIC(10, 2),

    -- ── Interaction features ──────────────────────────────────────────────────
    hour_x_HDD              NUMERIC(10, 4),
    hour_x_CDD              NUMERIC(10, 4),
    weekend_x_hour          NUMERIC(10, 4),
    cloudcover_x_hour       NUMERIC(10, 4),
    cloudcover_x_solar_hour NUMERIC(10, 4)
);

CREATE INDEX IF NOT EXISTS idx_feature_store_computed_at
    ON feature_store (computed_at DESC);
CREATE INDEX IF NOT EXISTS idx_feature_store_valid
    ON feature_store (is_valid, target_dt DESC);

COMMENT ON TABLE feature_store IS
    'One row per hour. 57 engineered features. Upserted by engineer_features task.';


-- =============================================================================
-- TABLE 4: prediction_log
-- Append-only. Every inference run logged — including reruns on same target_dt.
-- Enables model drift monitoring and A/B comparison across model versions.
-- =============================================================================
CREATE TABLE IF NOT EXISTS prediction_log (
    id              BIGSERIAL       PRIMARY KEY,
    prediction_id   UUID            NOT NULL DEFAULT uuid_generate_v4(),
    predicted_at    TIMESTAMPTZ     NOT NULL DEFAULT NOW(),

    -- What was predicted
    target_dt       TIMESTAMPTZ     NOT NULL,   -- the hour being forecasted
    horizon_hours   SMALLINT        NOT NULL DEFAULT 6,
    prediction_mw   NUMERIC(10, 2)  NOT NULL,

    -- Model metadata
    model_id        VARCHAR(50)     NOT NULL,   -- 'xgb_v1', 'xgb_v2', etc.
    feature_version VARCHAR(20)     NOT NULL DEFAULT 'v1',
    feature_count   SMALLINT,
    nan_feature_count SMALLINT      NOT NULL DEFAULT 0,

    -- DAG context
    dag_run_id      VARCHAR(200),
    task_id         VARCHAR(200)
);

CREATE INDEX IF NOT EXISTS idx_prediction_log_target_dt
    ON prediction_log (target_dt DESC);
CREATE INDEX IF NOT EXISTS idx_prediction_log_predicted_at
    ON prediction_log (predicted_at DESC);
CREATE INDEX IF NOT EXISTS idx_prediction_log_model_id
    ON prediction_log (model_id, predicted_at DESC);

COMMENT ON TABLE prediction_log IS
    'Append-only. Every inference run logged. Use for drift monitoring and model comparison.';


-- =============================================================================
-- TABLE 5: latest_predictions
-- One row per target_dt. Upserted after each inference run.
-- Actual demand backfilled by Task Group 2 once ISO-NE actuals are available.
-- error_mw recomputed on backfill.
-- =============================================================================
CREATE TABLE IF NOT EXISTS latest_predictions (
    target_dt       TIMESTAMPTZ     PRIMARY KEY,
    updated_at      TIMESTAMPTZ     NOT NULL DEFAULT NOW(),

    -- Prediction
    prediction_mw   NUMERIC(10, 2)  NOT NULL,
    predicted_at    TIMESTAMPTZ     NOT NULL,
    model_id        VARCHAR(50)     NOT NULL,
    prediction_id   UUID,                       -- FK to prediction_log.prediction_id

    -- Actuals (backfilled ~6h after target_dt by Task Group 2)
    actual_demand   NUMERIC(10, 2),             -- null until backfilled
    backfilled_at   TIMESTAMPTZ,                -- when actual was filled in

    -- Error (recomputed on backfill)
    error_mw        NUMERIC(10, 2),             -- prediction_mw - actual_demand
    abs_error_mw    NUMERIC(10, 2),             -- |error_mw|
    pct_error       NUMERIC(8, 4)               -- abs_error / actual * 100
);

CREATE INDEX IF NOT EXISTS idx_latest_pred_updated_at
    ON latest_predictions (updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_latest_pred_model_id
    ON latest_predictions (model_id, target_dt DESC);
CREATE INDEX IF NOT EXISTS idx_latest_pred_not_backfilled
    ON latest_predictions (target_dt)
    WHERE actual_demand IS NULL;

COMMENT ON TABLE latest_predictions IS
    'One row per hour. Latest prediction + actual demand once backfilled. error_mw recomputed on backfill.';


-- =============================================================================
-- VIEWS
-- =============================================================================

-- Recent performance: last 7 days of backfilled predictions
CREATE OR REPLACE VIEW v_recent_performance AS
SELECT
    target_dt,
    model_id,
    prediction_mw,
    actual_demand,
    error_mw,
    abs_error_mw,
    pct_error,
    predicted_at,
    backfilled_at
FROM latest_predictions
WHERE actual_demand IS NOT NULL
  AND target_dt >= NOW() - INTERVAL '7 days'
ORDER BY target_dt DESC;

-- Rolling RMSE / MAE / MAPE by model (last 30 days)
CREATE OR REPLACE VIEW v_model_accuracy AS
SELECT
    model_id,
    COUNT(*)                                        AS n_predictions,
    ROUND(SQRT(AVG(error_mw ^ 2))::NUMERIC, 1)     AS rmse_mw,
    ROUND(AVG(abs_error_mw)::NUMERIC, 1)            AS mae_mw,
    ROUND(AVG(pct_error)::NUMERIC, 3)               AS mape_pct,
    MIN(target_dt)                                  AS window_start,
    MAX(target_dt)                                  AS window_end
FROM latest_predictions
WHERE actual_demand IS NOT NULL
  AND target_dt >= NOW() - INTERVAL '30 days'
GROUP BY model_id
ORDER BY rmse_mw ASC;

-- Pending backfills: predictions older than 8h with no actual yet
CREATE OR REPLACE VIEW v_pending_backfills AS
SELECT
    target_dt,
    prediction_mw,
    model_id,
    predicted_at,
    EXTRACT(EPOCH FROM (NOW() - target_dt)) / 3600 AS hours_since_target
FROM latest_predictions
WHERE actual_demand IS NULL
  AND target_dt < NOW() - INTERVAL '8 hours'
ORDER BY target_dt ASC;


-- =============================================================================
-- HELPER FUNCTIONS
-- =============================================================================

-- Upsert latest_predictions and recompute error if actual is provided
CREATE OR REPLACE FUNCTION upsert_prediction(
    p_target_dt     TIMESTAMPTZ,
    p_prediction_mw NUMERIC,
    p_model_id      VARCHAR,
    p_predicted_at  TIMESTAMPTZ,
    p_prediction_id UUID
) RETURNS VOID AS $$
BEGIN
    INSERT INTO latest_predictions (
        target_dt, prediction_mw, model_id, predicted_at, prediction_id, updated_at
    ) VALUES (
        p_target_dt, p_prediction_mw, p_model_id, p_predicted_at, p_prediction_id, NOW()
    )
    ON CONFLICT (target_dt) DO UPDATE SET
        prediction_mw   = EXCLUDED.prediction_mw,
        model_id        = EXCLUDED.model_id,
        predicted_at    = EXCLUDED.predicted_at,
        prediction_id   = EXCLUDED.prediction_id,
        updated_at      = NOW();
END;
$$ LANGUAGE plpgsql;


-- Backfill actual demand and recompute error metrics
CREATE OR REPLACE FUNCTION backfill_actual(
    p_target_dt     TIMESTAMPTZ,
    p_actual_mw     NUMERIC
) RETURNS VOID AS $$
BEGIN
    UPDATE latest_predictions SET
        actual_demand   = p_actual_mw,
        backfilled_at   = NOW(),
        error_mw        = prediction_mw - p_actual_mw,
        abs_error_mw    = ABS(prediction_mw - p_actual_mw),
        pct_error       = ABS(prediction_mw - p_actual_mw) / NULLIF(p_actual_mw, 0) * 100,
        updated_at      = NOW()
    WHERE target_dt = p_target_dt;
END;
$$ LANGUAGE plpgsql;


-- =============================================================================
-- GRANTS (adjust role name to match your setup)
-- =============================================================================
-- CREATE ROLE forecast_app WITH LOGIN PASSWORD 'changeme';
-- GRANT SELECT, INSERT, UPDATE ON ALL TABLES IN SCHEMA public TO forecast_app;
-- GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO forecast_app;
-- GRANT EXECUTE ON ALL FUNCTIONS IN SCHEMA public TO forecast_app;
