"""RQ3: do cold and rain push Divvy riders from classic bikes onto e-bikes? The design and its formulas are in
results.ipynb, 7.3.

Choice model: e-bike share of the departures in a cell (docking station x date x hour x weekend x rider) on weather bins
of that hour, with station x hour x weekend and month fixed effects, weighted by departures. One regression per year
(2021-2026) and rider type, SE clustered by date, pooled by inverse variance. The weather is Open-Meteo's default
series, used only within a year because its model changes across years.

Run from the repository root:  python -m src.models.rq3_ebike       (~2 min, outputs in data/processed/rq3_ebike/)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils import paths

YEARS = [2021, 2022, 2023, 2024, 2025, 2026]
TRIPS = paths.TABLES / "trips_post2020.parquet"
WEATHER = paths.TABLES / "weather_bestmatch_loop_hourly.parquet"
HOURS = (6, 23)            # 06-23 h, so a cell's date is also its service day (Divvy's day runs 04:00 to 04:00)

TBINS = [-15, -10, -5, 0, 5, 10, 20, 25, 30]     # 5 C bins of hourly temperature, ref 15-20 C; -15 = below -10 C
TERMS = ([f"t{b:+d}" for b in TBINS] + ["rain_0.1-0.5", "rain_0.5-2", "rain_2+", "wet_after", "snow",
                                         "wind_3-5", "wind_5-7", "wind_7+"])


# --------------------------------------------------------------------------------------------------- weather
def register_weather(c, first_year: int = 2020):
    """Table wx(d, h, t, r, s, ws, rp3) on connection c, keyed on local date and hour.

    rp3 = largest hourly rain in the 3 previous hours (wet roads right after a shower)."""
    c.execute(f"""CREATE OR REPLACE TABLE wx AS
        SELECT time_local::DATE d, hour(time_local)::BIGINT h, temperature_2m t, rain r, snowfall s,
               wind_speed_10m ws,
               coalesce(max(rain) OVER (ORDER BY time_local ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING), 0) rp3
        FROM read_parquet('{WEATHER}') WHERE time_local >= TIMESTAMP '{first_year}-01-01'""")


def feats(df: pd.DataFrame) -> pd.DataFrame:
    """Weather indicator columns (TERMS) from columns t (C), r (rain mm/h), s (snowfall), ws (m/s), rp3."""
    t, r, s, ws, rp3 = (df[x].to_numpy(float) for x in ["t", "r", "s", "ws", "rp3"])
    tb = np.clip(np.floor(t / 5) * 5, -15, 30)
    F = {f"t{b:+d}": tb == b for b in TBINS}
    F["rain_0.1-0.5"] = (r >= 0.1) & (r < 0.5)
    F["rain_0.5-2"] = (r >= 0.5) & (r < 2)
    F["rain_2+"] = r >= 2
    F["wet_after"] = (r < 0.1) & (rp3 >= 0.5)
    F["snow"] = s > 0
    F["wind_3-5"] = (ws >= 3) & (ws < 5)
    F["wind_5-7"] = (ws >= 5) & (ws < 7)
    F["wind_7+"] = ws >= 7
    return pd.DataFrame({k: v.astype(float) for k, v in F.items()}, index=df.index)
