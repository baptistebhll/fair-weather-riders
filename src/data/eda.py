"""Profiling, quality checks and descriptive tables for the notebook (sections 2-6).

Every function runs a DuckDB query over the full harmonised trip table or reads one of the small derived
tables, and returns a pandas DataFrame. Nothing here changes the data.
"""
from __future__ import annotations

import glob
import os
import time

import numpy as np
import pandas as pd

from src.data import divvy

# ------------------------------------------------------------------------------------------------ size and format


def _size_mb(pattern: str) -> float:
    files = [f for f in glob.glob(pattern, recursive=True) if os.path.isfile(f)]
    return sum(os.path.getsize(f) for f in files) / 1e6


def _rows(pattern: str, c) -> int | None:
    files = [f for f in glob.glob(pattern, recursive=True) if os.path.isfile(f)]
    if not files:
        return None
    if files[0].endswith(".parquet"):
        return int(c.sql(f"SELECT count(*) FROM read_parquet({files!r})").fetchone()[0])
    if files[0].endswith(".csv"):
        return int(c.sql(f"SELECT count(*) FROM read_csv({files!r}, union_by_name=true)").fetchone()[0])
    return None


def inventory(datasets: list[dict]) -> pd.DataFrame:
    """Rows and size on disk for each dataset: dicts with name, pattern (glob), format, source, used_for."""
    c = divvy.duck()
    out = []
    for d in datasets:
        n_files = len([f for f in glob.glob(d["pattern"], recursive=True) if os.path.isfile(f)])
        out.append(dict(dataset=d["name"], source=d.get("source", ""), format=d.get("format", ""),
                        files=n_files, rows=_rows(d["pattern"], c) if d.get("count", True) else None,
                        size_mb=round(_size_mb(d["pattern"]), 1), used_for=d.get("used_for", "")))
    df = pd.DataFrame(out)
    df["rows"] = df["rows"].astype("Int64")
    return df


def timed(sql: str, c=None):
    """Run a query and return (result DataFrame, seconds)."""
    c = c or divvy.con()
    t0 = time.time()
    df = c.sql(sql).df()
    return df, time.time() - t0


def schema(c=None) -> pd.DataFrame:
    """Column names and types of the harmonised trip table."""
    c = c or divvy.con()
    return c.sql("DESCRIBE SELECT * FROM trips").df()[["column_name", "column_type"]]


# ------------------------------------------------------------------------------------------------ missing values


def null_shares(c=None) -> pd.DataFrame:
    """Share of missing values per column, separately for the two eras (pre-2020 and post-2020 schemas)."""
    c = c or divvy.con()
    cols = [r[0] for r in c.sql("DESCRIBE SELECT * FROM trips").fetchall() if r[0] not in ("era", "year", "month")]
    q = ", ".join(f'avg(("{x}" IS NULL)::DOUBLE) AS "{x}"' for x in cols)
    df = c.sql(f"SELECT era, count(*) AS n_trips, {q} FROM trips GROUP BY era ORDER BY era DESC").df()
    return df.set_index("era").T


# ------------------------------------------------------------------------------------------------ durations


def duration_quality(c=None) -> pd.DataFrame:
    """Per year: trips, censoring and odd durations. Pre-2020 durations use the published seconds field."""
    c = c or divvy.con()
    return c.sql("""
        WITH t AS (SELECT year, era, CASE WHEN era='pre2020' THEN duration_s_reported ELSE duration_s END AS d FROM trips)
        SELECT year, count(*) AS trips,
               count(*) FILTER (d <= 0) AS non_positive, count(*) FILTER (d > 0 AND d < 60) AS under_60s,
               count(*) FILTER (d > 86400) AS over_24h,
               round(median(d) / 60, 1) AS median_min, round(quantile_cont(d, 0.99) / 60, 1) AS p99_min
        FROM t GROUP BY year ORDER BY year""").df()


def duration_hist(c=None, bins_min=np.arange(0, 121, 1)) -> pd.DataFrame:
    """Histogram of ride time (minutes, 0-120) by era, after the 60 s - 24 h filter."""
    c = c or divvy.con()
    df = c.sql("""
        SELECT era, floor(CASE WHEN era='pre2020' THEN duration_s_reported ELSE duration_s END / 60) AS m, count(*) n
        FROM trips WHERE CASE WHEN era='pre2020' THEN duration_s_reported ELSE duration_s END BETWEEN 60 AND 86400
        GROUP BY ALL""").df()
    df = df[df.m < bins_min.max()]
    p = df.pivot_table(index="m", columns="era", values="n", fill_value=0)
    return p / p.sum()


# ------------------------------------------------------------------------------------------------ time series


def daily_trips(start="2013-06-27", end="2026-09-01") -> pd.DataFrame:
    """Trips per local calendar day, by rider and by bike class (from hourly_counts, which covers every trip)."""
    h = divvy.hourly_counts()
    h = h[(h.hour >= start) & (h.hour < end)]
    h["date"] = h.hour.dt.normalize()
    h["bike"] = np.where(h.rideable_type.isin(["electric_bike", "electric_scooter"]), "electric", "classic")
    d = h.pivot_table(index="date", columns="rider", values="trips", aggfunc="sum", fill_value=0)
    d["electric"] = h[h.bike == "electric"].groupby("date").trips.sum()
    d = d.reindex(pd.date_range(start, pd.Timestamp(end) - pd.Timedelta(days=1), freq="D"), fill_value=0)
    d.index.name = "date"
    d = d.fillna(0)
    d["trips"] = d[["member", "casual"]].sum(axis=1)
    return d.reset_index()


def rideable_shares_by_month(c=None) -> pd.DataFrame:
    """Monthly share of trips by rideable type (post-2020); docked_bike after Dec 2020 is a classic bike."""
    h = divvy.hourly_counts()
    h = h[h.era == "post2020"].copy()
    h["month"] = h.hour.dt.to_period("M").dt.to_timestamp()
    t = h.pivot_table(index="month", columns="rideable_type", values="trips", aggfunc="sum", fill_value=0)
    return t.div(t.sum(axis=1), axis=0)


def zero_trip_days(daily: pd.DataFrame, threshold: int = 50) -> pd.DataFrame:
    """Days with almost no trips: closures (polar vortex, 2020 unrest) or data loss, not low demand."""
    return daily[daily.trips < threshold][["date", "trips", "member", "casual"]]


# ------------------------------------------------------------------------------------------------ weather


def daily_weather(model: str = "era5") -> pd.DataFrame:
    """Daily weather at the Loop grid point: daytime (06-21 h) mean temperature and wind, precipitation total,
    wet daytime hours (>= 0.1 mm), snowfall total."""
    from src.data import weather_loop
    w = weather_loop.load(model)
    w["date"] = w.time_local.dt.normalize()
    w["day"] = w.time_local.dt.hour.between(6, 21)
    day = w[w.day].groupby("date").agg(temp=("temperature_2m", "mean"), wind=("wind_speed_10m", "mean"),
                                        wet_hours=("precipitation", lambda s: (s >= 0.1).sum()),
                                        gust=("wind_gusts_10m", "max"))
    tot = w.groupby("date").agg(precip=("precipitation", "sum"), snow=("snowfall", "sum"))
    return day.join(tot).reset_index()


def daily_panel(model: str = "era5") -> pd.DataFrame:
    """Daily trips joined to daily weather and the calendar (one row per day, 2013-06-27 .. 2026-08-31)."""
    from pandas.tseries.holiday import USFederalHolidayCalendar
    d = daily_trips().merge(daily_weather(model), on="date", how="left")
    hol = USFederalHolidayCalendar().holidays(d.date.min(), d.date.max())
    d["weekend"] = (d.date.dt.dayofweek >= 5) | d.date.isin(hol)
    d["year"], d["month"] = d.date.dt.year, d.date.dt.month
    d["log_trips"] = np.log(d.trips.clip(lower=1))
    return d


def weather_correlations(panel: pd.DataFrame, within: bool = True) -> pd.DataFrame:
    """Pearson correlations between log daily trips and the weather variables.

    within=False: raw correlations, dominated by the seasons (summer is warm, dry-ish and busy).
    within=True:  every variable is first demeaned within year x month and within weekday/holiday type, so the
                  correlation compares days of the same month and day type."""
    from src.models.fixed_effects import demean
    cols = ["log_trips", "temp", "precip", "wet_hours", "wind", "snow"]
    d = panel.dropna(subset=cols)
    d = d[d.trips >= 50]                 # closures are not demand
    X = d[cols].to_numpy(float)
    if within:
        g1 = pd.factorize(d.year.astype(str) + "-" + d.month.astype(str))[0]
        g2 = pd.factorize(d.date.dt.dayofweek.astype(str) + d.weekend.astype(str))[0]
        X = demean(X, [g1, g2])
    return pd.DataFrame(np.corrcoef(X.T), index=cols, columns=cols)


def wind_source_by_year() -> pd.DataFrame:
    """Mean 10 m wind speed per year in the two Open-Meteo series: ERA5 is stable, the default blend is not."""
    from src.data import weather_loop
    e, b = weather_loop.load("era5"), weather_loop.load("best_match")
    m = e.merge(b, on="time_local", suffixes=("_era5", "_default"))
    g = m.groupby(m.time_local.dt.year)
    return pd.DataFrame({"era5_mean_ms": g.wind_speed_10m_era5.mean(), "default_mean_ms": g.wind_speed_10m_default.mean(),
                         "corr": g.apply(lambda x: x.wind_speed_10m_era5.corr(x.wind_speed_10m_default))}).round(3)


def rain_source_agreement(threshold_mm: float = 0.25) -> pd.DataFrame:
    """Do the two airport gauges (1-minute data, Mar-Nov) and the reanalysis at the Loop agree on which hours are wet?"""
    from src.data import rain_1min, weather_loop
    m = rain_1min.load_minutes(["precip_mdw", "precip_ord"]) * 25.4
    g = m.groupby(m.index.floor("h") + pd.Timedelta("1h"))      # label an hour by its end, as Open-Meteo does
    p = g.sum().where(g.count() >= 54).set_axis(["gauge MDW", "gauge ORD"], axis=1)   # >= 90% of minutes present
    for model, name in [("era5", "ERA5 Loop"), ("best_match", "default blend Loop")]:
        p[name] = weather_loop.load(model).set_index("time_local").precipitation.reindex(p.index)
    pairs = [("gauge MDW", "gauge ORD"), ("gauge MDW", "ERA5 Loop"), ("gauge ORD", "ERA5 Loop"),
             ("gauge MDW", "default blend Loop")]
    rows = []
    for a, b in pairs:
        j = p[[a, b]].dropna()
        wa, wb = j[a] >= threshold_mm, j[b] >= threshold_mm
        po = (wa == wb).mean()
        pe = wa.mean() * wb.mean() + (1 - wa.mean()) * (1 - wb.mean())
        rows.append(dict(a=a, b=b, hours=len(j), wet_share_a=wa.mean(), wet_share_b=wb.mean(),
                         agreement=po, kappa=(po - pe) / (1 - pe), corr=j[a].corr(j[b])))
    return pd.DataFrame(rows).round(3)


# ------------------------------------------------------------------------------------------------ stations


def station_summary() -> pd.DataFrame:
    """How the canonical stations span the three station-ID schemes."""
    st = divvy.stations()
    span = (st.legacy_ids.str.len().gt(0).map({True: "legacy", False: ""}) + " "
            + st.v2_ids.str.len().gt(0).map({True: "v2", False: ""}) + " "
            + st.chi_ids.str.len().gt(0).map({True: "chi", False: ""})).str.split().str.join(" + ")
    return (st.assign(schemes=span).groupby("schemes")
            .agg(stations=("station_key", "size"), trips_started=("n_trips_start", "sum"),
                 public_racks=("is_public_rack", "sum"), test=("is_test", "sum"))
            .sort_values("trips_started", ascending=False))


def coordinate_precision(c=None, year: int = 2024) -> pd.DataFrame:
    """Dockless e-bike ends carry GPS rounded to 2 decimals (~1 km); station ends carry full coordinates."""
    c = c or divvy.con()
    return c.sql(f"""
        SELECT rideable_type, end_station_id IS NULL AS dockless_end, count(*) AS trips,
               avg((round(end_lat, 2) = end_lat AND round(end_lng, 2) = end_lng)::DOUBLE) AS share_2_decimals
        FROM trips WHERE year = {year} AND end_lat IS NOT NULL GROUP BY ALL ORDER BY ALL""").df()


def lost_records_2015(c=None) -> pd.DataFrame:
    """Pre-2020 trip ids are sequential, so gaps reveal unpublished trips: early Dec 2015 lost most of its records."""
    c = c or divvy.con()
    return c.sql("""
        WITH t AS (SELECT CAST(started_at AS DATE) AS day, TRY_CAST(trip_id AS BIGINT) AS id
                   FROM trips WHERE started_at >= TIMESTAMP '2015-11-28' AND started_at < TIMESTAMP '2015-12-10')
        SELECT day, count(*) AS published, max(id) - min(id) + 1 AS ids_issued,
               round(1 - count(*) / (max(id) - min(id) + 1), 3) AS share_missing
        FROM t GROUP BY day ORDER BY day""").df()
