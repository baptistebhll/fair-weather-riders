"""Hourly weather at the Loop grid point (41.8629, -87.6488) from the Open-Meteo archive, 2013-2026, in two series: ERA5
alone, homogeneous across years (wind in RQ2, comparisons across years), and Open-Meteo's default blend, whose wind jumps
when its model changes (used only within a year, RQ3). Local naive times; precipitation is labelled by the hour it ends.

Run from the repository root:  python -m src.data.weather_loop        (~1 min, raw JSON cached)"""
from __future__ import annotations

import json
import time

import pandas as pd
import requests

from src.utils import paths

LAT, LON = 41.8629, -87.6488
VARS = "temperature_2m,precipitation,rain,snowfall,wind_speed_10m,wind_direction_10m,wind_gusts_10m"
YEARS = range(2013, 2027)
LAST_DAY = "2026-08-31"          # the Divvy data end here
OUT = {"era5": paths.TABLES / "weather_era5_loop_hourly.parquet",
       "best_match": paths.TABLES / "weather_bestmatch_loop_hourly.parquet"}


def _raw_file(model: str, year: int):
    return paths.WEATHER_RAW / (f"openmeteo_era5_loop_{year}.json" if model == "era5" else f"openmeteo_bestmatch_loop_{year}.json")


def fetch(model: str = "era5") -> pd.DataFrame:
    """Download (or read cached) yearly JSON files and return one hourly frame."""
    paths.ensure(paths.WEATHER_RAW, paths.TABLES)
    frames = []
    for y in YEARS:
        f = _raw_file(model, y)
        a, b = f"{y}-01-01", (f"{y}-12-31" if y < 2026 else LAST_DAY)
        if not f.exists():
            params = dict(latitude=LAT, longitude=LON, start_date=a, end_date=b, hourly=VARS,
                          timezone="America/Chicago", wind_speed_unit="ms")
            if model == "era5":
                params["models"] = "era5"
            for k in range(5):
                r = requests.get("https://archive-api.open-meteo.com/v1/archive", params=params, timeout=120)
                if r.ok:
                    break
                time.sleep(10 * (k + 1))
            r.raise_for_status()
            f.write_text(r.text)
            time.sleep(2)
        h = pd.DataFrame(json.loads(f.read_text())["hourly"])
        h["time_local"] = pd.to_datetime(h.pop("time"))
        frames.append(h)
    w = pd.concat(frames, ignore_index=True).drop_duplicates("time_local").sort_values("time_local")
    return w.reset_index(drop=True)


def load(model: str = "era5") -> pd.DataFrame:
    """The hourly table (built by main() if missing)."""
    if not OUT[model].exists():
        fetch(model).to_parquet(OUT[model], index=False)
    return pd.read_parquet(OUT[model])


def main():
    """Fetch and write both series, then print yearly means and counts."""
    for model in OUT:
        w = fetch(model)
        w.to_parquet(OUT[model], index=False)
        print(model, len(w), w.time_local.min(), w.time_local.max())
        print(w.groupby(w.time_local.dt.year)[["wind_speed_10m", "temperature_2m", "precipitation"]]
              .agg(["mean", "count"]).round(2).to_string())


if __name__ == "__main__":
    main()
