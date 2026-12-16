"""Paths used across the project. Everything lives under one data folder, `<repo>/data` by default or $FWR_DATA:
raw/ (downloads: divvy, weather, portal) and processed/ (divvy, tables, rain_ridehail, wind, temperature)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("FWR_DATA", ROOT / "data"))

RAW = DATA / "raw"
PROCESSED = DATA / "processed"

DIVVY_RAW = RAW / "divvy"
WEATHER_RAW = RAW / "weather"
PORTAL_RAW = RAW / "portal"


DIVVY = PROCESSED / "divvy"            # trip table and station table
DIVVY_WORK = DIVVY / "_work"           # build cache (staged CSV -> parquet), can be deleted
TRIPS = DIVVY / "trips"               # one parquet file per month: 2021-01.parquet, ...
TABLES = PROCESSED / "tables"          # shared analysis tables (weather panels, slim trip tables)
WINDOW = ("2021-01-01", "2025-06-01")  # one station-ID system: start included, end excluded (both on the 1st)

RAIN_RIDEHAIL = PROCESSED / "rain_ridehail"  # RQ1: rain onsets and event-study tables
WIND = PROCESSED / "wind"                     # RQ3: hourly caches and the headwind table


def out(p: Path) -> Path:
    """An output folder, created on first use."""
    p.mkdir(parents=True, exist_ok=True)
    return p


def in_window(name: str) -> bool:
    """True if a name starting with YYYYMM, like the monthly zip 202407-divvy-tripdata.zip, is a month of WINDOW."""
    first, end = (d[:7].replace("-", "") for d in WINDOW)
    return name[:6].isdigit() and first <= name[:6] < end


def ensure(*dirs: Path) -> None:
    """Create the given folders if needed."""
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
