"""Read the harmonised Divvy trips (built by src/data/divvy_build/) through DuckDB: `con()` gives a connection with the
views trips, stations, station_ids and hourly_counts. Times are naive local Chicago time, as published."""
from __future__ import annotations

import duckdb
import pandas as pd

from src.utils import paths

_CON: duckdb.DuckDBPyConnection | None = None
SMALL = ("stations", "station_ids", "hourly_counts")


def duck(memory_limit: str = "4GB", threads: int = 4, temp_dir=None) -> duckdb.DuckDBPyConnection:
    """A fresh DuckDB connection with memory and thread limits and the Chicago time zone."""
    c = duckdb.connect()
    c.execute(f"SET memory_limit='{memory_limit}'; SET threads={int(threads)}; "
              "SET TimeZone='America/Chicago'; SET preserve_insertion_order=false; SET enable_progress_bar=false")
    if temp_dir is not None:
        c.execute(f"SET temp_directory='{temp_dir}'")
    return c


def register(c: duckdb.DuckDBPyConnection) -> duckdb.DuckDBPyConnection:
    """Create the views trips, stations, station_ids and hourly_counts on connection c."""
    c.execute(f"CREATE OR REPLACE VIEW trips AS SELECT * FROM read_parquet('{paths.TRIPS_GLOB}', "
              "hive_partitioning=true)")
    for name in SMALL:
        p = paths.DIVVY / f"{name}.parquet"
        if p.exists():
            c.execute(f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM read_parquet('{p}')")
    return c


def con(memory_limit: str = "4GB", threads: int = 4, fresh: bool = False) -> duckdb.DuckDBPyConnection:
    """Shared DuckDB connection with the trip views registered."""
    global _CON
    if _CON is not None and not fresh:
        return _CON
    c = register(duck(memory_limit, threads))
    if not fresh:
        _CON = c
    return c


# Station keys are stable across the three station-ID schemes; join through the crosswalk.
STATION_KEY_JOIN = """
    LEFT JOIN station_ids s ON s.id_scheme = t.id_scheme
         AND s.station_id IS NOT DISTINCT FROM t.start_station_id
         AND s.station_name IS NOT DISTINCT FROM t.start_station_name
    LEFT JOIN station_ids e ON e.id_scheme = t.id_scheme
         AND e.station_id IS NOT DISTINCT FROM t.end_station_id
         AND e.station_name IS NOT DISTINCT FROM t.end_station_name"""


def _small(name: str) -> pd.DataFrame:
    """One of the small derived tables in data/processed/divvy/."""
    return pd.read_parquet(paths.DIVVY / f"{name}.parquet")


def stations() -> pd.DataFrame:
    """One row per canonical station."""
    return _small("stations")


def hourly_counts() -> pd.DataFrame:
    """City-wide trips per local hour x rider x rideable type x era (covers every trip)."""
    return _small("hourly_counts")
