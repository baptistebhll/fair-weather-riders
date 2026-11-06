"""Quality checks and descriptive tables for the notebook. Every function returns a pandas DataFrame computed from the
trip table (a few columns, or one month at a time) or from a small derived table. Nothing here changes the data."""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

from src.data import divvy, weather_loop
from src.models.fixed_effects import demean
from src.utils import paths


def inventory(datasets: dict) -> pd.DataFrame:
    """Files and size on disk of each dataset, from {name: glob pattern}."""
    rows = []
    for name, pattern in datasets.items():
        files = [f for f in glob.glob(pattern, recursive=True) if os.path.isfile(f)]
        rows.append(dict(dataset=name, files=len(files), size_mb=round(sum(map(os.path.getsize, files)) / 1e6, 1)))
    return pd.DataFrame(rows)


def schema() -> pd.DataFrame:
    """Column names and types of the trip table."""
    t = divvy.month(2024, 7)
    return pd.DataFrame({"column_name": t.columns, "column_type": t.dtypes.astype(str).to_numpy()})


def null_shares() -> pd.DataFrame:
    """Share of missing values per column, counted one month at a time."""
    n, missing = 0, 0
    for f in divvy.trip_files():
        t = pd.read_parquet(f)
        n, missing = n + len(t), missing + t.isna().sum()
    return (missing / n).to_frame("share_missing")


def duration_quality() -> pd.DataFrame:
    """Per year: trips and odd durations."""
    d = divvy.trips(["year", "duration_s"])
    s = d.duration_s
    d = d.assign(non_positive=s <= 0, under_60s=(s > 0) & (s < 60), over_24h=s > 86400)
    return d.groupby("year").agg(
        trips=("duration_s", "size"), non_positive=("non_positive", "sum"), under_60s=("under_60s", "sum"),
        over_24h=("over_24h", "sum"), median_min=("duration_s", lambda x: round(x.median() / 60, 1)),
        p99_min=("duration_s", lambda x: round(x.quantile(0.99) / 60, 1))).reset_index()


def duration_hist() -> pd.Series:
    """Share of trips per whole minute of ride time, 0-120 min, after the 60 s - 24 h filter."""
    s = divvy.trips(["duration_s"]).duration_s
    n = (s[s.between(60, 86400)] // 60).value_counts().sort_index()
    return n[n.index < 120] / n.sum()


def daily_trips() -> pd.DataFrame:
    """Trips per local calendar day, by rider and by bike class."""
    h = divvy.hourly_counts()
    h["date"] = h.hour.dt.normalize()
    d = h.pivot_table(index="date", columns="rider", values="trips", aggfunc="sum", fill_value=0)
    d["electric"] = h[h.rideable_type.isin(["electric_bike", "electric_scooter"])].groupby("date").trips.sum()
    d = d.reindex(pd.date_range(paths.WINDOW[0], paths.WINDOW[1], freq="D", inclusive="left"), fill_value=0).fillna(0)
    d["trips"] = d[["member", "casual"]].sum(axis=1)
    return d.rename_axis("date").reset_index()


def rideable_shares_by_month() -> pd.DataFrame:
    """Monthly share of trips by bike-type label."""
    h = divvy.hourly_counts()
    h["month"] = h.hour.dt.to_period("M").dt.to_timestamp()
    t = h.pivot_table(index="month", columns="rideable_type", values="trips", aggfunc="sum", fill_value=0)
    return t.div(t.sum(axis=1), axis=0)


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


def weather_correlations(panel: pd.DataFrame, within: bool) -> pd.DataFrame:
    """Pearson correlations between log daily trips and the weather. within=True first demeans every variable within
    year x month and within day type, so the correlation compares days of the same month and day type."""
    cols = ["log_trips", "temp", "precip", "wet_hours", "wind", "snow"]
    X = panel[cols].to_numpy(float)
    if within:
        X = demean(X, [pd.factorize(panel.year * 100 + panel.month)[0],
                       pd.factorize(panel.date.dt.dayofweek.astype(str) + panel.weekend.astype(str))[0]])
    return pd.DataFrame(np.corrcoef(X.T), index=cols, columns=cols)


def station_summary() -> pd.DataFrame:
    """Stations and trips started, by kind of station."""
    st = divvy.stations()
    kind = np.select([st.is_test, st.is_public_rack], ["test", "public rack"], default="docking station")
    return (st.assign(kind=kind).groupby("kind").agg(stations=("station_id", "size"), trips_started=("n_trips_start", "sum"))
            .sort_values("trips_started", ascending=False))


def coordinate_precision(year: int = 2024) -> pd.DataFrame:
    """Dockless e-bike ends carry GPS rounded to 2 decimals (~1 km); station ends carry full coordinates."""
    t = divvy.trips(["rideable_type", "end_station_id", "end_lat", "end_lng"], years=[year]).dropna(subset=["end_lat"])
    rounded = (t.end_lat.round(2) == t.end_lat) & (t.end_lng.round(2) == t.end_lng)
    t = t.assign(dockless_end=t.end_station_id.isna(), share_2_decimals=rounded)
    return t.groupby(["rideable_type", "dockless_end"]).agg(
        trips=("share_2_decimals", "size"), share_2_decimals=("share_2_decimals", "mean")).reset_index()
