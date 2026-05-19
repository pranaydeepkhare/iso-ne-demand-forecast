"""
pipeline/features.py — V4

Builds the 64-feature DataFrame for 6H-ahead inference.

V4 adds over V3:
  - solar_elev        — sun elevation angle at feature time T
  - solar_elev_t6     — sun elevation at T+6 (the target hour)
  - solar_gen_proxy_t6 — T+6 solar × clear-sky factor (duck curve signal)

Target for training: LoadMw.shift(-6) — demand at T+6.
In inference: model output IS the 6h-ahead prediction directly.
"""

from __future__ import annotations

import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

STATIONS    = ["BDL", "HVN", "BDR", "HFD", "GON", "OXC"]
BASE_F      = 65.0
HORIZON     = 6
STREAK_CAP  = 7
MAX_NAN_OK  = 5
LAT_DEG     = 42.0   # New England latitude
SOLAR_NOON_UTC = 17.0  # ~solar noon for New England in UTC

MAJOR_HOLIDAYS: set[tuple[int, int]] = {(7,4),(12,25),(1,1),(6,19)}
_MAJOR_NAMES = {
    "Thanksgiving","ThanksgivingFriday","Christmas","IndependenceDay",
    "MemorialDay","LaborDay","MLKDay","MartinLutherKingJr","NewYearsDay",
}
_MINOR_NAMES = {
    "ColumbusDay","VeteransDay","PresidentsDay","WashingtonsBirthday","Juneteenth",
}


def build_features(df_in: pd.DataFrame) -> pd.DataFrame:
    df = df_in.copy().sort_values("target_dt").reset_index(drop=True)
    if not pd.api.types.is_datetime64_any_dtype(df["target_dt"]):
        df["target_dt"] = pd.to_datetime(df["target_dt"], utc=True)

    temp_cols       = _find_cols(df, ["temperature_2m"])
    cloudcover_cols = _find_cols(df, ["cloudcover", "cloud_cover"])
    wind_speed_cols = _find_cols(df, ["windspeed_10m", "wind_speed_10m"])
    wind_dir_cols   = _find_cols(df, ["winddirection_10m", "wind_direction_10m"])

    if not temp_cols:
        raise ValueError(f"No temperature_2m columns found. Available: {df.columns.tolist()}")

    df["temp_avg"]       = df[temp_cols].mean(axis=1)
    df["cloudcover_avg"] = df[cloudcover_cols].mean(axis=1) if cloudcover_cols else 0.0

    df = _add_time_features(df)
    df = _add_solar_features(df)
    df = _add_calendar_flags(df)
    df = _add_hdd_cdd(df, temp_cols)
    df = _add_persistence(df)
    df = _add_demand_lags(df)
    df = _add_interactions(df, cloudcover_cols)
    df = _add_dawn_temp(df, temp_cols)

    feature_list = _get_feature_list(df, cloudcover_cols, wind_speed_cols, wind_dir_cols)
    logger.info("build_features: %d features built on %d rows", len(feature_list), len(df))

    nan_count = df[feature_list].isnull().sum(axis=1)
    df["is_valid"]        = nan_count <= MAX_NAN_OK
    df["computed_at"]     = pd.Timestamp.now(tz="UTC")
    df["feature_version"] = "v4"

    output_cols = ["target_dt", "LoadMw"] + feature_list + [
        "computed_at", "feature_version", "is_valid"
    ]
    output_cols = [c for c in output_cols if c in df.columns]
    return df[output_cols].reset_index(drop=True)


# ── Feature group builders ─────────────────────────────────────────────────────

def _solar_elevation(hour_utc: float, day_of_year: int, lat_deg: float = LAT_DEG) -> float:
    """Approximate solar elevation angle for New England."""
    lat        = np.radians(lat_deg)
    decl       = np.radians(23.45 * np.sin(np.radians(360/365 * (day_of_year - 81))))
    hour_angle = np.radians(15 * (hour_utc - SOLAR_NOON_UTC))
    elev = np.degrees(np.arcsin(
        np.sin(lat) * np.sin(decl) +
        np.cos(lat) * np.cos(decl) * np.cos(hour_angle)
    ))
    return float(np.maximum(0, elev))


def _add_solar_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Solar position features for duck curve and morning ramp prediction.
    solar_elev_t6 is the most important — it tells the model how high the sun
    will be at the TARGET hour (T+6), driving solar generation suppression.
    """
    doy = df["target_dt"].dt.dayofyear.values

    df["solar_elev"] = np.array([
        _solar_elevation(h, d) for h, d in zip(df["hour"].values, doy)
    ])
    df["solar_elev_t6"] = np.array([
        _solar_elevation((h + HORIZON) % 24, d) for h, d in zip(df["hour"].values, doy)
    ])
    # Solar generation proxy at T+6: elevation × clear-sky factor
    df["solar_gen_proxy_t6"] = df["solar_elev_t6"] * (1 - df["cloudcover_avg"] / 100)
    return df


def _add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df["hour"]      = df["target_dt"].dt.hour
    df["dayofweek"] = df["target_dt"].dt.dayofweek
    df["month"]     = df["target_dt"].dt.month

    df["hour_raw"]        = df["hour"].astype(float)
    df["dayofweek_raw"]   = df["dayofweek"].astype(float)
    df["month_raw"]       = df["month"].astype(float)
    df["is_peak_hour"]    = df["hour"].between(16, 20).astype(int)
    df["is_morning_ramp"] = df["hour"].between(6,  9).astype(int)
    df["is_overnight"]    = (df["hour"] <= 5).astype(int)

    tz  = df["target_dt"].dt.tz
    ref = pd.Timestamp("2024-01-01", tz="UTC") if tz is not None else pd.Timestamp("2024-01-01")
    df["trend"]      = (df["target_dt"] - ref).dt.days.astype(float)
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    return df


def _add_calendar_flags(df: pd.DataFrame) -> pd.DataFrame:
    from pandas.tseries.holiday import USFederalHolidayCalendar
    cal      = USFederalHolidayCalendar()
    holidays = cal.holidays(start=df["target_dt"].min(), end=df["target_dt"].max(), return_name=True)

    major_dates = set(
        holidays[holidays.str.contains("|".join(_MAJOR_NAMES), case=False)].index.normalize()
    )
    minor_dates = set(
        holidays[holidays.str.contains("|".join(_MINOR_NAMES), case=False)].index.normalize()
    )
    dates = df["target_dt"].dt.normalize()
    for m, d in MAJOR_HOLIDAYS:
        mask = (df["target_dt"].dt.month == m) & (df["target_dt"].dt.day == d)
        major_dates.update(df.loc[mask, "target_dt"].dt.normalize().tolist())

    df["is_major_holiday"] = dates.isin(major_dates).astype(int)
    df["is_minor_holiday"] = dates.isin(minor_dates).astype(int)
    df.loc[df["is_major_holiday"] == 1, "is_minor_holiday"] = 0
    return df


def _add_hdd_cdd(df: pd.DataFrame, temp_cols: list[str]) -> pd.DataFrame:
    for col in temp_cols:
        station = _extract_station(col)
        temp_f  = _to_fahrenheit(df[col], col)
        df[f"HDD_{station}"] = np.maximum(0.0, BASE_F - temp_f)
        df[f"CDD_{station}"] = np.maximum(0.0, temp_f - BASE_F)
    hdd_cols = [c for c in df.columns if c.startswith("HDD_") and not c.endswith("avg")]
    cdd_cols = [c for c in df.columns if c.startswith("CDD_") and not c.endswith("avg")]
    df["HDD_avg"] = df[hdd_cols].mean(axis=1)
    df["CDD_avg"] = df[cdd_cols].mean(axis=1)
    return df


def _add_persistence(df: pd.DataFrame) -> pd.DataFrame:
    df["rolling_3d_HDD"] = df["HDD_avg"].shift(1).rolling(window=72, min_periods=48).mean()
    df["rolling_3d_CDD"] = df["CDD_avg"].shift(1).rolling(window=72, min_periods=48).mean()

    df["_date_key"] = df["target_dt"].dt.normalize()
    daily_temp = df.groupby("_date_key")["temp_avg"].mean()
    cold_thresh = (40 - 32) * 5/9 if daily_temp.median() < 40 else 40.0
    warm_thresh = (60 - 32) * 5/9 if daily_temp.median() < 40 else 60.0

    df["consecutive_cold_days"] = df["_date_key"].map(
        _consecutive_streak(daily_temp, lambda s: s < cold_thresh)
    )
    df["consecutive_warm_days"] = df["_date_key"].map(
        _consecutive_streak(daily_temp, lambda s: s > warm_thresh)
    )
    df.drop(columns=["_date_key"], errors="ignore", inplace=True)
    return df


def _add_demand_lags(df: pd.DataFrame) -> pd.DataFrame:
    for lag, name in [
        (6,"load_lag_6h"),(7,"load_lag_7h"),(8,"load_lag_8h"),
        (9,"load_lag_9h"),(10,"load_lag_10h"),(11,"load_lag_11h"),
        (12,"load_lag_12h"),(24,"load_lag_24h"),(48,"load_lag_48h"),(168,"load_lag_168h"),
    ]:
        df[name] = df["LoadMw"].shift(lag)
    return df


def _add_interactions(df: pd.DataFrame, cloudcover_cols: list[str]) -> pd.DataFrame:
    df["hour_x_HDD"]     = df["hour"] * df["HDD_avg"]
    df["hour_x_CDD"]     = df["hour"] * df["CDD_avg"]
    df["weekend_x_hour"] = df["is_weekend"] * df["hour"]
    if cloudcover_cols:
        df["cloudcover_x_hour"]       = df["cloudcover_avg"] * df["hour"]
        df["is_solar_hour"]           = df["hour"].between(10, 14).astype(int)
        df["cloudcover_x_solar_hour"] = df["cloudcover_avg"] * df["is_solar_hour"]
    return df


def _add_dawn_temp(df: pd.DataFrame, temp_cols: list[str]) -> pd.DataFrame:
    if not temp_cols:
        return df
    df["_date_key"] = df["target_dt"].dt.normalize()
    dawn_map  = df[df["hour"] == 6].groupby("_date_key")["temp_avg"].first()
    prev_map  = dawn_map.shift(1)
    df["dawn_temp"] = df["_date_key"].map(dawn_map)
    overnight = df["hour"] < 6
    df.loc[overnight, "dawn_temp"] = (
        df.loc[overnight, "_date_key"] - pd.Timedelta(days=1)
    ).map(prev_map)
    df["dawn_temp_x_HDD"] = df["dawn_temp"] * df["HDD_avg"]
    df.drop(columns=["_date_key"], errors="ignore", inplace=True)
    return df


# ── Feature list ───────────────────────────────────────────────────────────────

def _get_feature_list(
    df: pd.DataFrame,
    cloudcover_cols: list[str],
    wind_speed_cols: list[str],
    wind_dir_cols: list[str],
) -> list[str]:
    time_features = [
        "hour_raw", "dayofweek_raw", "month_raw",
        "is_peak_hour", "is_morning_ramp", "is_overnight", "trend",
    ]
    solar_features = ["solar_elev", "solar_elev_t6", "solar_gen_proxy_t6"]
    calendar_features = ["is_weekend", "is_major_holiday", "is_minor_holiday"]
    if "dawn_temp" in df.columns:
        calendar_features.append("dawn_temp")

    hdd_features  = sorted(c for c in df.columns if c.startswith("HDD_") and c != "HDD_avg")
    cdd_features  = sorted(c for c in df.columns if c.startswith("CDD_") and c != "CDD_avg")
    cloud_features = [c for c in cloudcover_cols if c in df.columns]
    wind_features  = [c for c in (wind_speed_cols + wind_dir_cols) if c in df.columns]

    persistence_features = [
        "rolling_3d_HDD", "rolling_3d_CDD",
        "consecutive_cold_days", "consecutive_warm_days",
    ]
    lag_features = [
        "load_lag_6h", "load_lag_7h", "load_lag_8h",
        "load_lag_9h", "load_lag_10h", "load_lag_11h",
        "load_lag_12h", "load_lag_24h", "load_lag_48h", "load_lag_168h",
    ]
    interaction_features = ["hour_x_HDD", "hour_x_CDD", "weekend_x_hour"]
    for c in ["cloudcover_x_hour", "cloudcover_x_solar_hour", "dawn_temp_x_HDD"]:
        if c in df.columns:
            interaction_features.append(c)

    all_features = (
        time_features + solar_features + calendar_features +
        hdd_features + cdd_features + cloud_features + wind_features +
        persistence_features + lag_features + interaction_features
    )
    return [f for f in all_features if f in df.columns]


# ── Utilities ──────────────────────────────────────────────────────────────────

def _find_cols(df: pd.DataFrame, keywords: list[str]) -> list[str]:
    kws = [k.lower() for k in keywords]
    return [c for c in df.columns if any(kw in c.lower() for kw in kws)]

def _extract_station(col_name: str) -> str:
    col_upper = col_name.upper()
    for s in STATIONS:
        if s in col_upper:
            return s
    return col_name.replace("-", "_").replace(" ", "_")

def _to_fahrenheit(series: pd.Series, col_name: str = "") -> pd.Series:
    if series.median() < 40:
        return series * 9/5 + 32
    return series

def _consecutive_streak(daily_series: pd.Series, condition, cap: int = STREAK_CAP) -> pd.Series:
    result, count = [], 0
    for val in condition(daily_series):
        count = min(count + 1, cap) if val else 0
        result.append(count)
    return pd.Series(result, index=daily_series.index)
