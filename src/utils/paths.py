"""Paths used across the project. Everything lives under one data folder, `<repo>/data` by default or $FWR_DATA:
raw/ (downloads: divvy, weather, portal) and processed/ (divvy, tables, rq1_rain, rq2_wind, rq3_ebike)."""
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
TRIPS_GLOB = str(DIVVY / "trips" / "*" / "*" / "*.parquet")
TABLES = PROCESSED / "tables"          # shared analysis tables (weather panels, slim trip tables)
WINDOW = ("2021-01-01", "2025-06-01")  # one station-ID system: start included, end excluded

RQ = {
    1: PROCESSED / "rq1_rain",
    2: PROCESSED / "rq2_wind",
    3: PROCESSED / "rq3_ebike",
}


def out(rq: int) -> Path:
    """Output folder of a research question, created on first use."""
    p = RQ[rq]
    p.mkdir(parents=True, exist_ok=True)
    return p


def ensure(*dirs: Path) -> None:
    """Create the given folders if needed."""
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
