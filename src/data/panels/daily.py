"""One row per day: the Divvy trips joined to the weather and the calendar, used in section 5 of the notebook."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.divvy import load
from src.data.weather import weather_loop
from src.utils import paths


def daily_trips() -> pd.DataFrame:
    """Trips per local calendar day, by rider and by bike class."""
    h = load.hourly_counts()
    h["date"] = h.hour.dt.normalize()
    d = h.pivot_table(index="date", columns="rider", values="trips", aggfunc="sum", fill_value=0)
    d["electric"] = h[h.rideable_type.isin(["electric_bike", "electric_scooter"])].groupby("date").trips.sum()
    d = d.reindex(pd.date_range(paths.WINDOW[0], paths.WINDOW[1], freq="D", inclusive="left"), fill_value=0).fillna(0)
    d["trips"] = d[["member", "casual"]].sum(axis=1)
    return d.rename_axis("date").reset_index()


def daily_panel() -> pd.DataFrame:
    """One row per day: trips, daytime (06-21 h) mean temperature and wind, wet daytime hours, total rain and snow, and
    the calendar."""
    from pandas.tseries.holiday import USFederalHolidayCalendar
    w = weather_loop.load()
    w["date"] = w.time_local.dt.normalize()
    day = w[w.time_local.dt.hour.between(6, 21)].groupby("date").agg(
        temp=("temperature_2m", "mean"), wind=("wind_speed_10m", "mean"), wet_hours=("precipitation", lambda s: (s >= 0.1).sum()))
    tot = w.groupby("date").agg(precip=("precipitation", "sum"), snow=("snowfall", "sum"))
    d = daily_trips().merge(day.join(tot).reset_index(), on="date", how="left")
    d["weekend"] = (d.date.dt.dayofweek >= 5) | d.date.isin(USFederalHolidayCalendar().holidays(*paths.WINDOW))
    d["year"], d["month"] = d.date.dt.year, d.date.dt.month
    d["log_trips"] = np.log(d.trips.clip(lower=1))
    return d
