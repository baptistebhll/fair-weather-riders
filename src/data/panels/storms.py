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


def divvy_counts(years) -> pd.Series:
    """City-wide Divvy starts per 15-min bin labelled like the ride-hail data: t covers [t - 7.5, t + 7.5) min."""
    from src.data.divvy import load
    d = load.trips(["started_at", "month", "rideable_type"], years=years)
    d = d[d.month.between(3, 11) & d.rideable_type.isin(["classic_bike", "docked_bike", "electric_bike"])]
    t = (d.started_at + pd.Timedelta(minutes=7.5)).dt.floor("15min")
    return t.value_counts().sort_index().rename_axis("t").rename("n")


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
    P["clean"] = clean = clean_mask(wet, P.index)
    for m in MODES:
        P[f"e_{m}"] = P.join(P[clean].groupby(KEYS)[m].mean().rename("e"), on=KEYS)["e"]
        P[f"y_{m}"] = np.log(P[m] + 1) - np.log(P[f"e_{m}"] + 1)
    return P


KEYS = ["year", "month", "daytype", "clock"]


def count_deviations(P: pd.DataFrame, N: pd.DataFrame) -> pd.DataFrame:
    """Like panel() for other counts per 15-min bin (columns of N, missing = 0 on days that have any): each count c,
    e_c its mean over clean bins of the same year, month, day type and clock time, and y_c = log(c + 1) - log(e_c + 1)."""
    X = P[KEYS + ["clean"]].join(N)
    out = pd.DataFrame(index=P.index)
    for c in N:
        e = X[X.clean].groupby(KEYS)[c].mean().rename("e")
        out[c] = X[c]
        out[f"e_{c}"] = X.join(e, on=KEYS)["e"]
        out[f"y_{c}"] = np.log(X[c] + 1) - np.log(out[f"e_{c}"] + 1)
    return out


def ratio_deviations(P: pd.DataFrame, R: pd.DataFrame) -> pd.DataFrame:
    """For each column of R (a positive ratio per 15-min bin, like fare per mile), y_<col> = log x - log(mean of x over
    clean bins of the same year, month, day type and clock time). Rows follow P, which gives the keys and clean bins."""
    X = P[KEYS + ["clean"]].join(R)
    out = pd.DataFrame(index=P.index)
    for c in R:
        e = X[X.clean].groupby(KEYS)[c].mean().rename("e")
        out[f"y_{c}"] = np.log(X[c]) - np.log(X.join(e, on=KEYS)["e"])
    return out
