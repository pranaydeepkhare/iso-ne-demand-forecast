"""
pipeline/inference.py

Load the XGBoost v1 model and run 6H-ahead demand predictions.

Handles:
  - Model loading from models/registry.yaml → models/xgb_v1/
  - Feature alignment (model trained on features_v1.pkl list)
  - Identity scaler (scaler.pkl is a dict, not a sklearn object)
  - Single-row and batch inference
  - Error logging and output metadata

Model artifacts (Handoff §7):
  models/xgb_v1/model.joblib   — XGBoost booster
  models/xgb_v1/features.pkl   — ordered list of 57 feature names
  models/xgb_v1/scaler.pkl     — identity dict (no scaling needed for XGBoost)
  models/xgb_v1/metadata.json  — hyperparameters, train date, metrics

Inference is <1ms per row (Handoff §5: "XGBoost over LSTM").
"""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from typing import Optional, Union

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Defaults ───────────────────────────────────────────────────────────────────
DEFAULT_REGISTRY = Path("models/registry.yaml")
DEFAULT_MODEL_DIR = Path("models/xgb_v1")


# ── Public API ─────────────────────────────────────────────────────────────────

def load_model(
    registry_path: Optional[Union[str, Path]] = None,
) -> dict:
    """
    Load model artifacts based on models/registry.yaml.

    Returns a model bundle dict:
        {
            "booster":   <XGBoost Booster>,
            "features":  <list of 57 feature names>,
            "metadata":  <dict from metadata.json>,
            "model_id":  <str, e.g. "xgb_v1">,
        }

    Falls back to DEFAULT_MODEL_DIR if registry not found.
    """
    registry_path = Path(registry_path) if registry_path else DEFAULT_REGISTRY

    model_dir, model_id = _resolve_model_dir(registry_path)
    logger.info("Loading model '%s' from %s", model_id, model_dir)

    booster  = joblib.load(model_dir / "model.joblib")
    features = _load_features(model_dir / "features.pkl")
    metadata = _load_metadata(model_dir / "metadata.json")

    # Scaler is an identity dict for XGBoost — log but don't apply
    scaler_path = model_dir / "scaler.pkl"
    if scaler_path.exists():
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)
        if isinstance(scaler, dict):
            logger.debug(
                "Scaler is identity dict (no-op for XGBoost) — %d entries", len(scaler)
            )

    bundle = {
        "booster":  booster,
        "features": features,
        "metadata": metadata,
        "model_id": model_id,
    }
    logger.info(
        "Model loaded: %s | %d features | best_round=%s",
        model_id,
        len(features),
        metadata.get("best_round", "?"),
    )
    return bundle


def predict(
    features_df: pd.DataFrame,
    model_bundle: dict,
    target_dt: Optional[pd.Timestamp] = None,
) -> dict:
    """
    Run 6H-ahead inference for one or more rows.

    Parameters
    ----------
    features_df  : DataFrame with model feature columns (from pipeline/features.py)
    model_bundle : dict returned by load_model()
    target_dt    : if provided, filters features_df to this single timestamp

    Returns
    -------
    For a single row:
        {
            "target_dt":      <pd.Timestamp — the hour being predicted>,
            "prediction_mw":  <float>,
            "model_id":       <str>,
            "feature_count":  <int>,
        }

    For multiple rows:
        {
            "predictions":    <pd.DataFrame with target_dt + prediction_mw columns>,
            "model_id":       <str>,
            "row_count":      <int>,
        }
    """
    booster  = model_bundle["booster"]
    features = model_bundle["features"]
    model_id = model_bundle["model_id"]

    # Filter to target timestamp if provided
    if target_dt is not None:
        mask = features_df["target_dt"] == pd.Timestamp(target_dt)
        if not mask.any():
            # Fuzzy match: floor to hour
            target_floor = pd.Timestamp(target_dt).floor("h")
            mask = features_df["target_dt"].dt.floor("h") == target_floor
        features_df = features_df[mask].copy()

    if features_df.empty:
        raise ValueError(
            f"No rows found in features_df"
            + (f" for target_dt={target_dt}" if target_dt else "")
        )

    # Align to model's expected feature list
    X = _align_features(features_df, features)

    import xgboost as xgb
    preds = booster.predict(xgb.DMatrix(X))

    if len(preds) == 1:
        mw = float(preds[0])
        dt = features_df["target_dt"].iloc[0] if "target_dt" in features_df.columns else target_dt
        logger.info("Prediction: %.0f MW for %s", mw, dt)
        return {
            "target_dt":     dt,
            "prediction_mw": round(mw, 1),
            "model_id":      model_id,
            "feature_count": len(features),
        }
    else:
        pred_df = features_df[["target_dt"]].copy() if "target_dt" in features_df.columns \
                  else pd.DataFrame()
        pred_df["prediction_mw"] = np.round(preds, 1)
        logger.info(
            "Batch prediction: %d rows | mean=%.0f MW | range=[%.0f, %.0f]",
            len(preds), preds.mean(), preds.min(), preds.max(),
        )
        return {
            "predictions": pred_df,
            "model_id":    model_id,
            "row_count":   len(preds),
        }


def predict_current_hour(
    features_df: pd.DataFrame,
    model_bundle: dict,
) -> dict:
    """
    Predict for the most recent (latest) row in features_df.
    Convenience wrapper for run.py and Airflow inference task.
    """
    latest_dt = features_df["target_dt"].max()
    return predict(features_df, model_bundle, target_dt=latest_dt)


# ── Internal helpers ───────────────────────────────────────────────────────────

def _resolve_model_dir(registry_path: Path) -> tuple[Path, str]:
    """Parse registry.yaml and return (model_dir, model_id)."""
    if not registry_path.exists():
        logger.warning(
            "Registry not found at %s — falling back to %s",
            registry_path, DEFAULT_MODEL_DIR,
        )
        return DEFAULT_MODEL_DIR, "xgb_v1"

    try:
        import yaml
        with open(registry_path) as f:
            registry = yaml.safe_load(f)
        model_id  = registry.get("active_model", "xgb_v1")
        model_cfg = registry.get("models", {}).get(model_id, {})
        weights   = model_cfg.get("weights", f"models/{model_id}/model.joblib")
        model_dir = Path(weights).parent
        return model_dir, model_id
    except Exception as exc:
        logger.warning("Could not parse registry %s: %s — using defaults", registry_path, exc)
        return DEFAULT_MODEL_DIR, "xgb_v1"


def _load_features(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"features.pkl not found at {path}")
    with open(path, "rb") as f:
        features = pickle.load(f)
    logger.debug("Loaded %d feature names from %s", len(features), path)
    return features


def _load_metadata(path: Path) -> dict:
    if not path.exists():
        logger.warning("metadata.json not found at %s — returning empty dict", path)
        return {}
    with open(path) as f:
        return json.load(f)


def _align_features(df: pd.DataFrame, expected_features: list[str]) -> pd.DataFrame:
    """
    Return a DataFrame with exactly the columns the model was trained on,
    in the correct order.

    Tries alternate column name patterns before filling missing with 0:
      BDL-cloudcover  ↔  cloudcover_BDL
      BDL-windspeed_10m ↔ windspeed_10m_BDL
    """
    df = df.copy()

    # Build alternate-name lookup from columns that exist in df
    # e.g. "cloudcover_BDL" can satisfy "BDL-cloudcover" and vice versa
    def find_alternate(feat: str, df_cols: set) -> str | None:
        # Pattern 1: "STATION-varname" → try "varname_STATION"
        if "-" in feat:
            station, var = feat.split("-", 1)
            alt = f"{var}_{station}"
            if alt in df_cols:
                return alt
        # Pattern 2: "varname_STATION" → try "STATION-varname"
        for station in ["BDL", "HVN", "BDR", "HFD", "GON", "OXC"]:
            if feat.endswith(f"_{station}"):
                var = feat[: -(len(station) + 1)]
                alt = f"{station}-{var}"
                if alt in df_cols:
                    return alt
        return None

    df_cols = set(df.columns)
    missing = []
    for feat in expected_features:
        if feat not in df_cols:
            alt = find_alternate(feat, df_cols)
            if alt:
                df[feat] = df[alt]
                logger.debug("Remapped column %s → %s", alt, feat)
            else:
                missing.append(feat)

    if missing:
        logger.warning(
            "Features missing from input (filling with 0): %s", missing
        )
        for col in missing:
            df[col] = 0.0

    extra = [c for c in df.columns if c not in expected_features and c != "target_dt"]
    if extra:
        logger.debug("Dropping %d extra columns not in model features", len(extra))

    X = df[expected_features].copy()

    null_counts = X.isnull().sum()
    null_cols   = null_counts[null_counts > 0]
    if not null_cols.empty:
        logger.warning(
            "NaN values in feature matrix (will produce unreliable predictions):\n%s",
            null_cols.to_string(),
        )

    return X
