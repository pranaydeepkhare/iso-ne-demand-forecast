"""
pipeline/sources/isone.py

ISO-NE Webservices API — demand data fetcher.

Endpoints used
--------------
  /fiveminutesystemload/current          → single latest reading
  /fiveminutesystemload/day/{date}       → all 5-min readings for one day
  /fiveminutesystemload/datetimerange/   → range query

Auth: HTTP Basic (free registration).
Credentials loaded from config/local.yaml or environment variables:
  ISONE_USER, ISONE_PASS

Demand valid range (ISO-NE New England): 5,000 – 30,000 MW.
Any reading outside this is flagged as suspect.
"""

from __future__ import annotations

import os
import time
import logging
from datetime import datetime, timedelta, timezone
from typing import Optional

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .base import DataSource

logger = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────
BASE_URL    = "https://webservices.iso-ne.com/api/v1.1"
MW_MIN      = 5_000   # MW — ISO-NE New England floor
MW_MAX      = 30_000  # MW — ISO-NE New England ceiling
TIMEOUT     = 30      # seconds per request
MAX_RETRIES = 3


def _build_session(username: str, password: str) -> requests.Session:
    session = requests.Session()
    session.auth = (username, password)
    session.headers.update({"Accept": "application/json"})
    retry = Retry(
        total=MAX_RETRIES,
        backoff_factor=1.0,
        status_forcelist=[429, 500, 502, 503, 504],
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def _load_credentials(config_path: Optional[str] = None) -> tuple[str, str]:
    """
    Load ISO-NE credentials. Priority order:
      1. Environment variables ISONE_USER / ISONE_PASS
      2. config/local.yaml (key: isone.username / isone.password)
      3. config_path argument
    """
    user = os.environ.get("ISONE_USER")
    pw   = os.environ.get("ISONE_PASS")
    if user and pw:
        return user, pw

    # Try YAML config
    paths = list(filter(None, [config_path, "config/local.yaml", "config/cloud.yaml"]))
    for path in paths:
        try:
            import yaml
            with open(path) as f:
                cfg = yaml.safe_load(f)
            isone_cfg = cfg.get("isone", {})
            user = isone_cfg.get("username") or isone_cfg.get("user")
            pw   = isone_cfg.get("password") or isone_cfg.get("pass")
            if user and pw:
                logger.info("Loaded ISO-NE credentials from %s", path)
                return user, pw
        except FileNotFoundError:
            continue
        except Exception as exc:
            logger.warning("Could not parse %s: %s", path, exc)

    raise EnvironmentError(
        "ISO-NE credentials not found. Set ISONE_USER / ISONE_PASS environment "
        "variables, or add isone.username / isone.password to config/local.yaml."
    )


class ISONESource(DataSource):
    """
    Fetches ISO-NE 5-minute system load data and aggregates to hourly.

    Usage
    -----
        src = ISONESource()
        current = src.fetch_current()          # single latest MW float
        df_raw  = src.fetch_demand(hours=90)   # hourly df, last N hours
    """

    def __init__(self, config_path: Optional[str] = None):
        user, pw = _load_credentials(config_path)
        self._session = _build_session(user, pw)

    # ── Public API ─────────────────────────────────────────────────────────────

    def fetch_current(self) -> float:
        """
        Return the single most-recent system load in MW.
        Uses /fiveminutesystemload/current.
        ISO-NE publishes with ~3-4 minute lag.
        """
        url  = f"{BASE_URL}/fiveminutesystemload/current.json"
        resp = self._session.get(url, timeout=TIMEOUT)
        resp.raise_for_status()
        data = resp.json()

        # Normalise both possible envelope shapes
        records = (
            data.get("FiveMinSystemLoads", {}).get("FiveMinSystemLoad")
            or data.get("FiveMinSystemLoad")
            or []
        )
        if isinstance(records, dict):
            records = [records]
        if not records:
            raise ValueError("ISO-NE /current returned empty payload")

        mw = float(records[0].get("LoadMw", records[0].get("Load", 0)))
        logger.info("ISO-NE current load: %.0f MW", mw)
        return mw

    def fetch_demand(
        self,
        hours: int = 90,
        end_dt: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """
        Fetch and aggregate ISO-NE 5-minute demand to hourly MW.

        Parameters
        ----------
        hours   : how many hours of history to pull (default 90)
        end_dt  : end of window (default now UTC)

        Returns
        -------
        DataFrame with columns: target_dt (UTC, hourly), LoadMw
        """
        if end_dt is None:
            end_dt = datetime.now(timezone.utc)
        start_dt = end_dt - timedelta(hours=hours)

        df_5min = self._fetch_range(start_dt, end_dt)
        df_hourly = self._aggregate_hourly(df_5min)
        self.validate(df_hourly)
        return df_hourly

    def fetch_historical(
        self, start_dt: datetime, end_dt: datetime
    ) -> pd.DataFrame:
        """
        Bulk historical pull — used for backfill or training data refresh.
        Same output schema as fetch_demand.
        """
        df_5min   = self._fetch_range(start_dt, end_dt)
        df_hourly = self._aggregate_hourly(df_5min)
        self.validate(df_hourly)
        return df_hourly

    # ── Validation ─────────────────────────────────────────────────────────────

    def validate(self, df: pd.DataFrame) -> bool:
        self._require_columns(df, ["target_dt", "LoadMw"], source="ISONESource")
        self._check_row_count(df, min_rows=1, source="ISONESource")

        # Range check
        out_of_range = df[(df["LoadMw"] < MW_MIN) | (df["LoadMw"] > MW_MAX)]
        if not out_of_range.empty:
            logger.warning(
                "ISONESource: %d rows outside valid MW range [%d, %d]:\n%s",
                len(out_of_range), MW_MIN, MW_MAX,
                out_of_range[["target_dt", "LoadMw"]].to_string(),
            )

        # Null check
        null_count = df["LoadMw"].isna().sum()
        if null_count:
            raise ValueError(f"ISONESource: {null_count} null LoadMw values after aggregation")

        return True

    def describe(self) -> str:
        return (
            f"ISONESource | {BASE_URL}/fiveminutesystemload/ | "
            f"Auth: HTTP Basic | Valid MW range: [{MW_MIN}, {MW_MAX}]"
        )

    # ── Private helpers ────────────────────────────────────────────────────────

    def _fetch_range(self, start_dt: datetime, end_dt: datetime) -> pd.DataFrame:
        """
        Pull 5-minute readings for [start_dt, end_dt] by iterating day-by-day.
        ISO-NE range endpoint can be flaky for long windows; day endpoint is stable.
        """
        all_records = []
        cursor = start_dt.date()
        end_date = end_dt.date()

        while cursor <= end_date:
            date_str = cursor.strftime("%Y%m%d")
            url = f"{BASE_URL}/fiveminutesystemload/day/{date_str}.json"
            try:
                resp = self._session.get(url, timeout=TIMEOUT)
                resp.raise_for_status()
                data = resp.json()
                records = (
                    data.get("FiveMinSystemLoads", {}).get("FiveMinSystemLoad")
                    or data.get("FiveMinSystemLoad")
                    or []
                )
                if isinstance(records, dict):
                    records = [records]
                all_records.extend(records)
                logger.debug("ISO-NE: fetched %d 5-min rows for %s", len(records), date_str)
            except requests.HTTPError as exc:
                logger.warning("ISO-NE fetch failed for %s: %s", date_str, exc)

            cursor += timedelta(days=1)
            time.sleep(0.1)  # polite rate limiting

        if not all_records:
            raise ValueError(f"ISO-NE returned no data for range {start_dt} → {end_dt}")

        df = pd.DataFrame(all_records)
        df = self._normalise_columns(df)

        # Filter to requested window
        ts_start = pd.Timestamp(start_dt).tz_localize("UTC") if start_dt.tzinfo is None else pd.Timestamp(start_dt).tz_convert("UTC")
        ts_end   = pd.Timestamp(end_dt).tz_localize("UTC") if end_dt.tzinfo is None else pd.Timestamp(end_dt).tz_convert("UTC")
        df = df[(df["target_dt"] >= ts_start) & (df["target_dt"] <= ts_end)]
        return df.reset_index(drop=True)

    @staticmethod
    def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
        """
        ISO-NE JSON schema can vary by endpoint version.
        Normalise to target_dt (UTC) and LoadMw.
        """
        # Datetime column: try several known field names
        for dt_col in ["BeginDate", "begin_date", "Timestamp", "timestamp"]:
            if dt_col in df.columns:
                df["target_dt"] = pd.to_datetime(df[dt_col], utc=True)
                break
        else:
            # Construct from date + HourEnding pattern if present
            if "Date" in df.columns and "HourEnding" in df.columns:
                df["target_dt"] = pd.to_datetime(
                    df["Date"] + " " + df["HourEnding"].str.zfill(4), utc=True
                )
            else:
                raise ValueError(
                    f"Cannot identify datetime column. Available: {df.columns.tolist()}"
                )

        # Load column
        for mw_col in ["LoadMw", "Load", "SystemLoad", "load_mw"]:
            if mw_col in df.columns:
                df["LoadMw"] = pd.to_numeric(df[mw_col], errors="coerce")
                break
        else:
            raise ValueError(
                f"Cannot identify LoadMw column. Available: {df.columns.tolist()}"
            )

        return df[["target_dt", "LoadMw"]].dropna(subset=["target_dt"])

    @staticmethod
    def _aggregate_hourly(df_5min: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregate 5-minute snapshots to hourly mean.

        ISO-NE 5-min values are instantaneous MW snapshots, not energy integrals.
        Mean of 12 readings = correct hourly average (EDA: intra-hour CV = 1.27%).
        """
        df = df_5min.copy()
        df["target_dt"] = df["target_dt"].dt.floor("h")
        hourly = (
            df.groupby("target_dt", as_index=False)["LoadMw"]
            .mean()
            .rename(columns={"LoadMw": "LoadMw"})
        )
        hourly = hourly.sort_values("target_dt").reset_index(drop=True)
        return hourly
