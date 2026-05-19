import sys
import pandas as pd
import psycopg2
from datetime import datetime, timezone
import uuid

sys.path.insert(0, '/home/hp_envy/demand_hourly')
from pipeline.inference import load_model, predict
from pathlib import Path

# DB connection
conn = psycopg2.connect(
    host="172.20.16.1", port=5432,
    dbname="energy_forecast", user="postgres", password="postgres"
)
cur = conn.cursor()

# Load model
model_bundle = load_model(Path('models/registry.yaml'))

# Fetch all valid feature rows from feature_store
df = pd.read_sql("""
    SELECT * FROM feature_store
    WHERE is_valid = TRUE
    ORDER BY target_dt
""", conn)

print(f"Running predictions for {len(df)} rows...")

for _, row in df.iterrows():
    target_dt = row['target_dt']
    prediction_id = str(uuid.uuid4())
    predicted_at = datetime.now(timezone.utc)

    try:
        result = predict(pd.DataFrame([row]), model_bundle)
        prediction_mw = result['prediction_mw']

        # Insert prediction_log
        cur.execute("""
            INSERT INTO prediction_log
                (prediction_id, predicted_at, target_dt, horizon_hours,
                 prediction_mw, model_id, feature_version)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT DO NOTHING
        """, (prediction_id, predicted_at, target_dt, 6,
              prediction_mw, 'xgb_v1', 'v1'))

        # Upsert latest_predictions
        cur.execute("""
            INSERT INTO latest_predictions
                (target_dt, prediction_mw, predicted_at, model_id,
                 prediction_id, updated_at)
            VALUES (%s, %s, %s, %s, %s, NOW())
            ON CONFLICT (target_dt) DO UPDATE SET
                prediction_mw = EXCLUDED.prediction_mw,
                predicted_at  = EXCLUDED.predicted_at,
                model_id      = EXCLUDED.model_id,
                prediction_id = EXCLUDED.prediction_id,
                updated_at    = NOW()
        """, (target_dt, prediction_mw, predicted_at, 'xgb_v1', prediction_id))

    except Exception as e:
        print(f"  Skipped {target_dt}: {e}")

conn.commit()
print("Predictions done.")

# Now backfill actuals from latest_observations
print("Backfilling actuals...")
cur.execute("""
    UPDATE latest_predictions lp SET
        actual_demand = lo.load_mw,
        backfilled_at = NOW(),
        error_mw      = lp.prediction_mw - lo.load_mw,
        abs_error_mw  = ABS(lp.prediction_mw - lo.load_mw),
        pct_error     = ABS(lp.prediction_mw - lo.load_mw) / NULLIF(lo.load_mw, 0) * 100,
        updated_at    = NOW()
    FROM latest_observations lo
    WHERE lp.target_dt = lo.target_dt
      AND lo.load_mw IS NOT NULL
      AND lp.actual_demand IS NULL
""")
conn.commit()

# Summary
cur.execute("SELECT COUNT(*) FROM latest_predictions")
total = cur.fetchone()[0]
cur.execute("SELECT COUNT(*) FROM latest_predictions WHERE actual_demand IS NOT NULL")
backfilled = cur.fetchone()[0]
cur.execute("SELECT ROUND(AVG(abs_error_mw)::numeric, 1) FROM latest_predictions WHERE actual_demand IS NOT NULL")
mae = cur.fetchone()[0]

print(f"Done: {total} predictions | {backfilled} with actuals | MAE = {mae} MW")
cur.close()
conn.close()
