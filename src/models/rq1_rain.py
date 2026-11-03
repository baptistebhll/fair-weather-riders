"""RQ1, rain: Divvy trips around rain onsets. The design and its formulas are in results.ipynb, 7.1.

Event study on the 1-minute rain onsets (src/data/rain_1min.py), Divvy alone in 5-min bins. A bin is "clean" if no
gauge is wet within +-3 h.

Run from the repository root:  python -m src.models.rq1_rain        (~10 s once the onsets exist; data/processed/rq1_rain/)
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from src.data import divvy, rain_1min
from src.utils import paths

HOL = USFederalHolidayCalendar().holidays("2013-01-01", "2025-12-31")
YEARS_A = (2014, 2015, 2016, 2017, 2018, 2019, 2021, 2022)      # Divvy-only event study (2020 left out)
BIKES = "(rideable_type IS NULL OR rideable_type IN ('classic_bike', 'docked_bike', 'electric_bike'))"


def out() -> Path:
    """Output folder of RQ1."""
    return paths.out(1)


def pct(x):
    """Log effect to % change."""
    return 100 * np.expm1(x)


# ------------------------------------------------------------------------------------------------- shared helpers
def daytype(t) -> np.ndarray:
    """'we' for weekends and US federal holidays, 'wd' for other days."""
    t = pd.DatetimeIndex(t)
    return np.where((t.dayofweek >= 5) | t.normalize().isin(HOL), "we", "wd")


def clean_mask(wet: pd.Series, idx, freq: str) -> np.ndarray:
    """True for bins with no wet minute (either gauge) within +-3 h. Missing minutes count as dry."""
    near = wet.fillna(0).rolling("361min", center=True).max()
    near.index = near.index.floor(freq)
    near = near.groupby(level=0).max()
    return near.reindex(pd.DatetimeIndex(idx).floor(freq)).values == 0


def add_expected(P: pd.DataFrame, cols, wet: pd.Series, freq: str) -> pd.DataFrame:
    """Add clean, e_<col> (mean over clean bins of the same year, month, day type, clock) and y_<col>."""
    P["day"] = P.index.normalize()
    P["clock"] = P.index - P.day
    P["year"], P["month"] = P.index.year, P.index.month
    P["dt"] = daytype(P.index)
    P["clean"] = clean_mask(wet, P.index, freq)
    keys = ["year", "month", "dt", "clock"]
    for c in cols:
        e = P[P.clean].groupby(keys)[c].mean().rename("e")
        P[f"e_{c}"] = P.join(e, on=keys)["e"]
        P[f"y_{c}"] = np.log(P[c] + 1) - np.log(P[f"e_{c}"] + 1)
    return P


def day_bins(days, freq: str) -> pd.DatetimeIndex:
    """Every bin of the given days at frequency freq."""
    step = pd.Timedelta(freq)
    return pd.DatetimeIndex(np.concatenate([pd.date_range(d, d + pd.Timedelta("1D") - step, freq=freq).values
                                            for d in days]))


def boot_dates(E: pd.DataFrame, col: str, rng, n: int = 2000):
    """E: one row per onset with columns date and col. Mean over onsets and a percentile CI from resampling DATES.
    Returns (mean, lo, hi, n_onsets)."""
    g = E.dropna(subset=[col]).groupby("date")[col].agg(["sum", "size"])
    if len(g) < 3:
        return np.nan, np.nan, np.nan, int(g["size"].sum())
    s, c = g["sum"].values, g["size"].values
    idx = rng.integers(0, len(g), (n, len(g)))
    bs = s[idx].sum(1) / c[idx].sum(1)
    return s.sum() / c.sum(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), int(c.sum())


def effects(P: pd.DataFrame, col: str, windows, rng, t: str = "k") -> pd.DataFrame:
    """Per window (label, lo, hi): mean over onsets of each onset's mean `col` over lo <= t < hi, in %, with a 95% CI
    from resampling onset dates."""
    rows = []
    for lab, lo, hi in windows:
        E = P[(P[t] >= lo) & (P[t] < hi)].groupby(["event", "date"])[col].mean().reset_index()
        mu, a, b, n = boot_dates(E, col, rng)
        rows.append(dict(window=lab, pct=pct(mu), lo=pct(a), hi=pct(b), n_events=n, n_dates=E.dropna().date.nunique()))
    return pd.DataFrame(rows)


def divvy_counts(c, years, minutes: int) -> pd.Series:
    """City-wide Divvy bike starts per bin [t, t + w), Mar-Nov. Scooters are left out."""
    d = c.sql(f"""
        SELECT time_bucket(INTERVAL {minutes} MINUTE, started_at) AS t, count(*) AS n
        FROM trips WHERE year IN ({",".join(map(str, years))}) AND month BETWEEN 3 AND 11 AND {BIKES}
        GROUP BY t ORDER BY t""").df()
    return d.set_index("t").n


# ------------------------------------------------------------------------------------------------- Divvy only, 5 min
WINDOWS_A = [(-60, -30), (-30, 0), (0, 15), (15, 30), (30, 60), (60, 120), (120, 240)]


def frame5(counts: pd.Series, wet: pd.Series) -> pd.DataFrame:
    """5-min Divvy frame on every day with trips: n, clean, e_n, y_n."""
    days = sorted(counts.index.normalize().unique())
    idx = day_bins(days, "5min")
    return add_expected(counts.reindex(idx, fill_value=0).to_frame("n"), ["n"], wet, "5min")


def event_offsets(f: pd.DataFrame, on: pd.DataFrame, step: int = 5) -> pd.DataFrame:
    """Per onset, bins from -150 to +300 min: k = bin centre - onset minute, yn = y - pre-window mean."""
    per = []
    for t in on.t:
        pre = f.loc[t - pd.Timedelta("120min"): t - pd.Timedelta("31min"), "y_n"].dropna()
        w = f.loc[t - pd.Timedelta("150min"): t + pd.Timedelta("300min"), ["y_n"]].dropna()
        if len(pre) == 0 or len(w) == 0:
            continue
        w["k"] = (w.index + pd.Timedelta(minutes=step / 2) - t) / pd.Timedelta("1min")
        w["yn"] = w.y_n - pre.mean()
        w["event"], w["date"] = t, t.normalize()
        per.append(w[["k", "yn", "event", "date"]])
    return pd.concat(per, ignore_index=True)


def windows_a(P: pd.DataFrame, rng) -> pd.DataFrame:
    """Divvy-only effect in each window of WINDOWS_A (5-min design, 95% CI from onset dates)."""
    return effects(P, "yn", [(f"[{a},{b})", a, b) for a, b in WINDOWS_A], rng)


def storm_stats(P: pd.DataFrame, a: float = 60, b: float = 120) -> pd.DataFrame:
    """Spread across storms of the per-onset effect in [a, b) min. An onset without a dry baseline there drops out."""
    per = P[(P.k >= a) & (P.k < b)].groupby("event").yn.mean()
    v = pct(per)
    return pd.DataFrame([dict(window=f"[{a},{b})", n_onsets=len(v), mean_of_logs_pct=pct(per.mean()),
                              median_pct=v.median(), share_below_0=(v < 0).mean(),
                              share_below_minus_third=(v < -100 / 3).mean(),
                              q25_pct=v.quantile(0.25), q75_pct=v.quantile(0.75))])


# ------------------------------------------------------------------------------------------------- run
def load_wet() -> pd.Series:
    """City wet-minute series (builds the minute table and the onsets first if they are missing)."""
    if not rain_1min.onsets_path().exists():
        rain_1min.build()
    return rain_1min.load_minutes(["wet"]).wet


def divvy_only(c, wet, o):
    """Run the 5-min Divvy-only design on the onsets of YEARS_A and write its tables."""
    rng = np.random.default_rng(7)
    on = rain_1min.load_onsets(YEARS_A)
    f = frame5(divvy_counts(c, YEARS_A, 5), wet)
    P = event_offsets(f, on[on.t.dt.normalize().isin(set(f.day))])
    P.to_parquet(o / "es_divvy_bins.parquet", index=False)
    windows_a(P, rng).to_csv(o / "es_divvy_windows.csv", index=False)
    storm_stats(P).to_csv(o / "es_divvy_storm_stats.csv", index=False)
    print(f"Divvy only: {P.event.nunique()} onsets")


def main():
    """Build the onsets if needed and run the Divvy-only design."""
    t0 = time.time()
    o = out()
    wet = load_wet()
    c = divvy.con(memory_limit="4GB", threads=3, fresh=True)
    divvy_only(c, wet, o)
    print(pd.read_csv(o / "es_divvy_windows.csv").round(1).to_string(index=False))
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
