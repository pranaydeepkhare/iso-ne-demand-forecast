"""
pipeline/sources/open_meteo.py

Open-Meteo weather fetcher — historical archive + live forecast.

Stations (Connecticut, covering ISO-NE New England):
  BDL — Hartford Bradley International  (41.9389, -72.6833)
  HVN — New Haven Tweed Airport         (41.2639, -72.8872)
  BDR — Bridgeport Sikorsky Airport     (41.1634, -73.1262)
  HFD — Hartford City                   (41.7637, -72.6851)
  GON — Groton New London Airport       (41.3301, -72.0451)
  OXC — Waterbury Oxford Airport        (41.4786, -73.1352)

Variables fetched (per station):
  temperature_2m, cloudcover, windspeed_10m, winddirection_10m

Auth: None (Open-Meteo is free for non-commercial use).
Historical:  archive-api.open-meteo.com/v1/archive
Forecast:    api.open-meteo.com/v1/forecast
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Optional

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .base import DataSource

logger = logging.getLogger(__name__)

# ── Station registry ───────────────────────────────────────────────────────────
STATIONS: dict[str, dict] = {
    "BDL": {"lat": 41.9389, "lon": -72.6833, "name": "Hartford Bradley Intl"},
    "HVN": {"lat": 41.2639, "lon": -72.8872, "name": "New Haven Tweed"},
    "BDR": {"lat": 41.1634, "lon": -73.1262, "name": "Bridgeport Sikorsky"},
    "HFD": {"lat": 41.7637, "lon": -72.6851, "name": "Hartford City"},
    "GON": {"lat": 41.3301, "lon": -72.0451, "name": "Groton New London"},
    "OXC": {"lat": 41.4786, "lon": -73.1352, "name": "Waterbury Oxford"},
}

HOURLY_VARIABLES = [
    "temperature_2m",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
]

# Maps Open-Meteo API variable names → canonical column prefix used in features.py
# Keeps consistency regardless of API version renaming
VARIABLE_CANONICAL = {
    "temperature_2m":    "temperature_2m",
    "cloud_cover":       "cloudcover",       # new API name → legacy training name
    "cloudcover":        "cloudcover",
    "wind_speed_10m":    "windspeed_10m",    # new API name → legacy training name
    "windspeed_10m":     "windspeed_10m",
    "wind_direction_10m": "winddirection_10m",
    "winddirection_10m": "winddirection_10m",
}

ARCHIVE_URL  = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL      = "https://api.open-meteo.com/v1/forecast"
HIST_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
TIMEOUT      = 30
MAX_RETRIES  = 3


def _build_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=MAX_RETRIES,
        backoff_factor=1.5,
        status_forcelist=[429, 500, 502, 503, 504],
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


class OpenMeteoSource(DataSource):
    """
    Fetches weather data from Open-Meteo for all 6 Connecticut stations.

    Usage
    -----
        src = OpenMeteoSource()

        # Backfill / training data
        df_hist = src.fetch_historical("2024-01-01", "2026-05-01")

        # Live inference — forecast API, covers next 7 days
        df_fc = src.fetch_forecast(hours_ahead=12)

        # Typical pipeline call: historical up to yesterday + forecast for today/tomorrow
        df_wx = src.fetch_for_inference(horizon_hours=6)
    """

    def __init__(self):
        self._session = _build_session()

    # ── Public API ─────────────────────────────────────────────────────────────

    def fetch_historical(
        self,
        start_date: str | datetime,
        end_date: str | datetime,
    ) -> pd.DataFrame:
        """
        Pull archived hourly weather for all stations.
        Uses archive-api.open-meteo.com — no forecast, no NWP lag.

        Note (known limitation from Handoff §5): archive API does not provide
        6H-ahead forecasts — it returns actuals. Training uses actuals; live
        inference uses the forecast API. Estimated impact: 50-150 MW RMSE.

        Parameters
        ----------
        start_date, end_date : "YYYY-MM-DD" or datetime objects

        Returns
        -------
        Wide DataFrame: one row per hour, columns {variable}_{STATION}
        """
        start_str = _date_str(start_date)
        end_str   = _date_str(end_date)

        frames = []
        for station_code, coords in STATIONS.items():
            params = {
                "latitude":         coords["lat"],
                "longitude":        coords["lon"],
                "start_date":       start_str,
                "end_date":         end_str,
                "hourly":           ",".join(HOURLY_VARIABLES),
                "timezone":         "UTC",
                "temperature_unit": "celsius",
            }
            df_station = self._get_hourly(ARCHIVE_URL, params, station_code)
            frames.append(df_station)
            time.sleep(0.2)  # polite rate limiting

        df = self._merge_stations(frames)
        self.validate(df)
        logger.info(
            "OpenMeteo historical: %d rows, %s → %s",
            len(df), start_str, end_str,
        )
        return df

    def fetch_forecast(self, hours_ahead: int = 12) -> pd.DataFrame:
        """
        Pull live hourly weather forecast for all stations.
        Uses api.open-meteo.com — covers up to 7 days ahead.

        Parameters
        ----------
        hours_ahead : how many future hours to pull (default 12)

        Returns
        -------
        Wide DataFrame: one row per hour, columns {variable}_{STATION}
        """
        now         = datetime.now(timezone.utc)
        start_str   = now.strftime("%Y-%m-%d")
        # +2 days covers any hours_ahead up to 48 within the 7-day window
        end_dt      = now + timedelta(hours=hours_ahead + 24)
        end_str     = end_dt.strftime("%Y-%m-%d")

        frames = []
        for station_code, coords in STATIONS.items():
            params = {
                "latitude":         coords["lat"],
                "longitude":        coords["lon"],
                "hourly":           ",".join(HOURLY_VARIABLES),
                "timezone":         "UTC",
                "temperature_unit": "celsius",
                "forecast_days":    3,
            }
            df_station = self._get_hourly(FORECAST_URL, params, station_code)
            frames.append(df_station)
            time.sleep(0.2)

        df = self._merge_stations(frames)
        # Trim to the requested window
        cutoff = pd.Timestamp(now).tz_convert("UTC") + pd.Timedelta(hours=hours_ahead)
        df = df[df["target_dt"] <= cutoff].copy()
        self.validate(df)
        logger.info("OpenMeteo forecast: %d rows, next %d hours", len(df), hours_ahead)
        return df

    def fetch_historical_forecast(self, start_date: str, end_date: str) -> pd.DataFrame:
        """
        Fetch archived NWP forecast output — matches v2 training distribution.
        Uses historical-forecast-api.open-meteo.com (available from 2022 onwards).
        """
        frames = []
        for code, coords in STATIONS.items():
            params = {
                "latitude":         coords["lat"],
                "longitude":        coords["lon"],
                "start_date":       start_date,
                "end_date":         end_date,
                "hourly":           ",".join(HOURLY_VARIABLES),
                "timezone":         "UTC",
                "temperature_unit": "celsius",
            }
            import requests as _requests
            resp = _requests.get(HIST_FORECAST_URL, params=params, timeout=60)
            resp.raise_for_status()
            hourly = resp.json().get("hourly", {})
            times  = hourly.get("time", [])
            df = pd.DataFrame({"target_dt": pd.to_datetime(times, utc=True)})
            for var in HOURLY_VARIABLES:
                canonical = f"{VARIABLE_CANONICAL.get(var, var)}_{code}"
                df[canonical] = pd.to_numeric(hourly.get(var, [None]*len(times)), errors="coerce")
            frames.append(df)
            import time as _time
            _time.sleep(0.3)

        result = frames[0]
        for f in frames[1:]:
            result = pd.merge(result, f, on="target_dt", how="outer")
        return result.sort_values("target_dt").reset_index(drop=True)

    def fetch_for_inference(
        self,
        horizon_hours: int = 6,
        history_hours: int = 96,
    ) -> pd.DataFrame:
        """
        Convenience method for the pipeline's engineer_features task.

        Fetches:
          - Recent historical actuals (last `history_hours` — for rolling features)
          - Forecast data up to T+horizon_hours (for current conditions)

        Merges and returns a single DataFrame covering the needed window.
        """
        now       = datetime.now(timezone.utc)
        hist_start = now - timedelta(hours=history_hours)

        # Use historical forecast API to match v2 training distribution
        try:
            df_hist = self.fetch_historical_forecast(
                hist_start.strftime("%Y-%m-%d"), now.strftime("%Y-%m-%d")
            )
        except Exception as e:
            logger.warning("Historical forecast API failed (%s) — falling back to archive", e)
            df_hist = self.fetch_historical(hist_start.strftime("%Y-%m-%d"), now.strftime("%Y-%m-%d"))
        df_fc   = self.fetch_forecast(hours_ahead=horizon_hours + 2)

        # Combine: prefer forecast rows for the overlap, historical elsewhere
        df_combined = (
            pd.concat([df_hist, df_fc])
            .sort_values("target_dt")
            .drop_duplicates(subset="target_dt", keep="last")
            .reset_index(drop=True)
        )
        return df_combined

    # ── Validation ─────────────────────────────────────────────────────────────

    def validate(self, df: pd.DataFrame) -> bool:
        self._require_columns(df, ["target_dt"], source="OpenMeteoSource")
        self._check_row_count(df, min_rows=1, source="OpenMeteoSource")

        # At least one temperature column must be present
        temp_cols = [c for c in df.columns if "temperature_2m" in c]
        if not temp_cols:
            raise ValueError("OpenMeteoSource: no temperature_2m columns found after merge")

        null_pct = df[temp_cols].isna().mean().max()
        if null_pct > 0.10:
            logger.warning(
                "OpenMeteoSource: %.0f%% null values in temperature columns", null_pct * 100
            )

        return True

    def describe(self) -> str:
        station_list = ", ".join(STATIONS.keys())
        return (
            f"OpenMeteoSource | Stations: {station_list} | "
            f"Archive: {ARCHIVE_URL} | Forecast: {FORECAST_URL} | Auth: None"
        )

    # ── Private helpers ────────────────────────────────────────────────────────

    def _get_hourly(
        self, url: str, params: dict, station_code: str
    ) -> pd.DataFrame:
        """Fetch one station, return tidy DataFrame with {var}_{STATION} columns."""
        resp = self._session.get(url, params=params, timeout=TIMEOUT)
        resp.raise_for_status()
        data = resp.json()

        hourly = data.get("hourly", {})
        times  = hourly.get("time", [])
        if not times:
            raise ValueError(
                f"OpenMeteo returned empty hourly block for station {station_code}"
            )

        df = pd.DataFrame({"target_dt": pd.to_datetime(times, utc=True)})
        for var in HOURLY_VARIABLES:
            values = hourly.get(var, [None] * len(times))
            # Normalize to canonical format: cloudcover_BDL, windspeed_10m_BDL, etc.
            # Maps new API names (cloud_cover, wind_speed_10m) to legacy training names
            canonical = VARIABLE_CANONICAL.get(var, var)
            df[f"{canonical}_{station_code}"] = pd.to_numeric(values, errors="coerce")

        logger.debug(
            "OpenMeteo %s (%s): %d rows", station_code, url.split("/")[2], len(df)
        )
        return df

    @staticmethod
    def _merge_stations(frames: list[pd.DataFrame]) -> pd.DataFrame:
        """Outer-merge all station DataFrames on target_dt."""
        if not frames:
            raise ValueError("OpenMeteoSource: no station frames to merge")
        df = frames[0]
        for frame in frames[1:]:
            df = pd.merge(df, frame, on="target_dt", how="outer")
        return df.sort_values("target_dt").reset_index(drop=True)


# ── Module-level helper ────────────────────────────────────────────────────────

def _date_str(d: str | datetime) -> str:
    if isinstance(d, str):
        return d
    return d.strftime("%Y-%m-%d")
