"""
pipeline/sources/base.py
Abstract interface that all data sources implement.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from datetime import datetime
import pandas as pd


class DataSource(ABC):
    """
    All data sources must implement validate() and describe().
    Fetch methods are source-specific and defined in subclasses.
    """

    @abstractmethod
    def validate(self, df: pd.DataFrame) -> bool:
        """
        Sanity-check a freshly fetched DataFrame.
        Raise ValueError with a descriptive message on failure.
        Returns True if all checks pass.
        """

    @abstractmethod
    def describe(self) -> str:
        """Human-readable description of the source (name, URL, auth)."""

    # ── Shared helpers ─────────────────────────────────────────────────────────

    @staticmethod
    def _require_columns(df: pd.DataFrame, cols: list[str], source: str) -> None:
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"[{source}] Missing columns: {missing}")

    @staticmethod
    def _check_row_count(df: pd.DataFrame, min_rows: int, source: str) -> None:
        if len(df) < min_rows:
            raise ValueError(
                f"[{source}] Expected at least {min_rows} rows, got {len(df)}"
            )

    @staticmethod
    def _check_no_gaps(
        dt_series: pd.Series, freq: str, source: str, max_gap_hours: int = 2
    ) -> None:
        """Check for unexpected gaps in a datetime series."""
        dt_sorted = dt_series.sort_values().reset_index(drop=True)
        diffs = dt_sorted.diff().dropna()
        expected = pd.Timedelta(freq)
        large_gaps = diffs[diffs > expected * max_gap_hours]
        if not large_gaps.empty:
            gap_times = dt_sorted[large_gaps.index].tolist()
            raise ValueError(
                f"[{source}] {len(large_gaps)} gap(s) > {max_gap_hours}× expected "
                f"frequency ({freq}). First gap at: {gap_times[0]}"
            )
