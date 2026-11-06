"""Quality checks and descriptive tables for the notebook. Every function returns a pandas DataFrame from a DuckDB query
over the trip table or from a small derived table. Nothing here changes the data."""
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


def schema(c) -> pd.DataFrame:
    """Column names and types of the trip table."""
    return c.sql("DESCRIBE SELECT * FROM trips").df()[["column_name", "column_type"]]


def null_shares(c) -> pd.DataFrame:
    """Share of missing values per column."""
    cols = [r[0] for r in c.sql("DESCRIBE SELECT * FROM trips").fetchall()]
    q = ", ".join(f'avg(("{x}" IS NULL)::DOUBLE) AS "{x}"' for x in cols)
    return c.sql(f"SELECT {q} FROM trips").df().T.set_axis(["share_missing"], axis=1)


def duration_quality(c) -> pd.DataFrame:
    """Per year: trips and odd durations."""
    return c.sql("""
        SELECT year, count(*) AS trips, count(*) FILTER (duration_s <= 0) AS non_positive,
               count(*) FILTER (duration_s > 0 AND duration_s < 60) AS under_60s,
               count(*) FILTER (duration_s > 86400) AS over_24h, round(median(duration_s) / 60, 1) AS median_min,
               round(quantile_cont(duration_s, 0.99) / 60, 1) AS p99_min
        FROM trips GROUP BY year ORDER BY year""").df()


def duration_hist(c) -> pd.Series:
    """Share of trips per whole minute of ride time, 0-120 min, after the 60 s - 24 h filter."""
    d = c.sql("""SELECT floor(duration_s / 60) AS m, count(*) AS n FROM trips WHERE duration_s BETWEEN 60 AND 86400
                 GROUP BY m ORDER BY m""").df().set_index("m").n
    return d[d.index < 120] / d.sum()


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


def coordinate_precision(c, year: int = 2024) -> pd.DataFrame:
    """Dockless e-bike ends carry GPS rounded to 2 decimals (~1 km); station ends carry full coordinates."""
    return c.sql(f"""
        SELECT rideable_type, end_station_id IS NULL AS dockless_end, count(*) AS trips,
               avg((round(end_lat, 2) = end_lat AND round(end_lng, 2) = end_lng)::DOUBLE) AS share_2_decimals
        FROM trips WHERE year = {year} AND end_lat IS NOT NULL GROUP BY ALL ORDER BY ALL""").df()
