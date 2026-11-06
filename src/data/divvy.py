"""Read the Divvy trips built by src/data/divvy_build/: one parquet file per month in data/processed/divvy/trips/, plus
the station table and the hourly counts. Times are naive local Chicago time, as published."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.utils import paths


def trip_files() -> list[Path]:
    """The monthly trip files, oldest first."""
    return sorted(paths.TRIPS.glob("*.parquet"))


def month(year: int, month: int, columns: list[str] | None = None) -> pd.DataFrame:
    """The trips that started in one month."""
    return pd.read_parquet(paths.TRIPS / f"{year}-{month:02d}.parquet", columns=columns)


def trips(columns: list[str], years=None) -> pd.DataFrame:
    """A few columns of every trip, or of the given years only. Ask for few columns: there are 24 million trips."""
    return pd.read_parquet(paths.TRIPS, columns=columns, filters=[("year", "in", list(years))] if years else None)


def stations() -> pd.DataFrame:
    """One row per station."""
    return pd.read_parquet(paths.DIVVY / "stations.parquet")


def hourly_counts() -> pd.DataFrame:
    """City-wide trips per local hour x rider x rideable type."""
    return pd.read_parquet(paths.DIVVY / "hourly_counts.parquet")
