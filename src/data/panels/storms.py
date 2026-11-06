"""City-wide trips per 15 minutes around the rain, for RQ1: Divvy and ride-hail in one table, each compared with rain-free
bins of the same year, month, day type and clock time."""
from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from src.utils import paths

HOL = USFederalHolidayCalendar().holidays(paths.WINDOW[0], paths.WINDOW[1])
BIKES = "rideable_type IN ('classic_bike', 'docked_bike', 'electric_bike')"
MODES = {"divvy": "Divvy", "rh": "ride-hail"}


def divvy_counts(c, years) -> pd.Series:
    """City-wide Divvy starts per 15-min bin labelled like the ride-hail data: t covers [t - 7.5, t + 7.5) min."""
    d = c.sql(f"""SELECT time_bucket(INTERVAL 15 MINUTE, started_at + INTERVAL 450 SECOND) AS t, count(*) AS n FROM trips
                  WHERE year IN {years} AND month BETWEEN 3 AND 11 AND {BIKES} GROUP BY t ORDER BY t""").df()
    return d.set_index("t").n


def clean_mask(wet: pd.Series, idx) -> np.ndarray:
    """True for bins with no wet minute (either gauge) within +-3 h. Missing minutes count as dry."""
    near = wet.fillna(0).rolling("361min", center=True).max()
    near.index = near.index.floor("15min")
    return near.groupby(level=0).max().reindex(pd.DatetimeIndex(idx).floor("15min")).values == 0


def panel(rh: pd.Series, bikes: pd.Series, wet: pd.Series) -> pd.DataFrame:
    """15-min panel on every Divvy day; ride-hail is missing where it was not pulled. For each mode: e_<m>, the mean over
    clean bins of the same year, month, day type and clock time, and y_<m>, the log deviation from it."""
    days = sorted(set(bikes.index.normalize()))
    idx = pd.DatetimeIndex(np.concatenate([pd.date_range(d, periods=96, freq="15min").values for d in days]))
    P = pd.DataFrame({"divvy": bikes.reindex(idx, fill_value=0), "rh": rh.reindex(idx)}, index=idx)
    P["day"], P["year"], P["month"] = P.index.normalize(), P.index.year, P.index.month
    P["clock"] = P.index - P.day
    P["daytype"] = (P.index.dayofweek >= 5) | P.day.isin(HOL)
    clean = clean_mask(wet, P.index)
    keys = ["year", "month", "daytype", "clock"]
    for m in MODES:
        P[f"e_{m}"] = P.join(P[clean].groupby(keys)[m].mean().rename("e"), on=keys)["e"]
        P[f"y_{m}"] = np.log(P[m] + 1) - np.log(P[f"e_{m}"] + 1)
    return P
