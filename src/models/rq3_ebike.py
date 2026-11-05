"""RQ3: do cold and rain push Divvy riders from classic bikes onto e-bikes? The design and its formulas are in
results.ipynb, 7.3.

Choice model: e-bike share of the departures in a cell (docking station x date x hour x weekend x rider) on weather bins
of that hour, with station x hour x weekend and month fixed effects, weighted by departures. One regression per year
(2021-2026) and rider type, SE clustered by date, pooled by inverse variance. The weather is Open-Meteo's default
series, used only within a year because its model changes across years.

Run from the repository root:  python -m src.models.rq3_ebike       (~2 min, outputs in data/processed/rq3_ebike/)
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src.models.fixed_effects import demean, ivw, ols_cluster
from src.utils import paths

YEARS = [2021, 2022, 2023, 2024, 2025, 2026]
TRIPS = paths.TABLES / "trips_post2020.parquet"
WEATHER = paths.TABLES / "weather_bestmatch_loop_hourly.parquet"
HOURS = (6, 23)            # 06-23 h, so a cell's date is also its service day (Divvy's day runs 04:00 to 04:00)

TBINS = [-15, -10, -5, 0, 5, 10, 20, 25, 30]     # 5 C bins of hourly temperature, ref 15-20 C; -15 = below -10 C
TERMS = ([f"t{b:+d}" for b in TBINS] + ["rain_0.1-0.5", "rain_0.5-2", "rain_2+", "wet_after", "snow",
                                         "wind_3-5", "wind_5-7", "wind_7+"])
TERM_LABELS = {"t-15": "below -10 °C", "t-10": "-10 to -5 °C", "t-5": "-5 to 0 °C", "t+0": "0 to 5 °C",
               "t+5": "5 to 10 °C", "t+10": "10 to 15 °C", "t+20": "20 to 25 °C", "t+25": "25 to 30 °C",
               "t+30": "30 °C and above", "rain_0.1-0.5": "rain 0.1-0.5 mm/h", "rain_0.5-2": "rain 0.5-2 mm/h",
               "rain_2+": "rain 2+ mm/h", "wet_after": "dry hour after rain", "snow": "snowing",
               "wind_3-5": "wind 3-5 m/s", "wind_5-7": "wind 5-7 m/s", "wind_7+": "wind 7+ m/s"}


def connect():
    """DuckDB connection with the memory and thread limits used for RQ3."""
    from src.data import divvy
    return divvy.duck(memory_limit="4GB", threads=3)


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


# --------------------------------------------------------------------------------------------------- choice model
def cells_sql(src: str, year: int) -> str:
    """Departure cells of one year: docking station k x date sd x hour hr x weekend x rider -> departures dep and
    e-bike departures dep_e. src: a relation with the columns of trips_post2020."""
    return f"""
SELECT skey k, started_at::DATE sd, hour(started_at) hr, isodow(started_at) >= 6 wkend, rider,
       count(*) dep, count(*) FILTER (WHERE bike = 'ebike') dep_e
FROM {src}
WHERE year = {int(year)} AND skey IS NOT NULL AND NOT s_rack AND bike IN ('classic', 'ebike')
  AND hour(started_at) BETWEEN {HOURS[0]} AND {HOURS[1]}
GROUP BY ALL"""


def choice_cells(c, year: int) -> pd.DataFrame:
    """Cells of one year with the weather of their hour (needs register_weather(c) first)."""
    d = c.sql(f"""SELECT x.*, w.t, w.r, w.s, w.ws, w.rp3
                  FROM ({cells_sql(f"read_parquet('{TRIPS}')", year)}) x
                  JOIN wx w ON w.d = x.sd AND w.h = x.hr""").df()
    d["mo"] = pd.to_datetime(d.sd).dt.month.to_numpy()
    return d


def fit_choice(d: pd.DataFrame, year: int) -> list[dict]:
    """One weighted regression of the e-bike share on the weather bins per rider type; coefficients in pp."""
    F = feats(d)
    rows = []
    for rider, s in d.groupby("rider"):
        w = s.dep.to_numpy(float)
        X = F.loc[s.index]
        X = X.loc[:, (X.to_numpy() * w[:, None]).sum(0) > 0]          # bins that never occur in that year
        fe = s.groupby(["k", "hr", "wkend"], sort=False, observed=True).ngroup().to_numpy()
        M = demean(np.column_stack([(s.dep_e / s.dep).to_numpy(float), X.to_numpy()]), [fe, s.mo.to_numpy()], w)
        b, V = ols_cluster(M[:, 0], M[:, 1:], pd.factorize(s.sd)[0], w)
        for i, term in enumerate(X.columns):
            rows.append(dict(year=year, rider=rider, term=term, coef_pp=100 * b[i], se_day=100 * np.sqrt(V[i, i]),
                             cells=len(s), departures=w.sum(), ebike_share=s.dep_e.sum() / w.sum(),
                             exposure=(X[term].to_numpy() * w).sum()))
    return rows


def pool(coefs: pd.DataFrame) -> pd.DataFrame:
    """Inverse-variance pooling of the yearly coefficients per rider x term, with a 95% CI."""
    rows = []
    for (rider, term), g in coefs.groupby(["rider", "term"]):
        b, V, _, _ = ivw(g.coef_pp.to_numpy()[:, None], (g.se_day.to_numpy() ** 2)[:, None, None])
        b, se = b[0], np.sqrt(V[0, 0])
        rows.append(dict(rider=rider, term=term, coef_pp=b, se_day=se, lo=b - 1.96 * se, hi=b + 1.96 * se,
                         years=len(g), departures=g.departures.sum(), exposure=g.exposure.sum()))
    order = {t: i for i, t in enumerate(TERMS)}
    return pd.DataFrame(rows).sort_values(["rider", "term"], key=lambda x: x.map(order) if x.name == "term" else x)


# --------------------------------------------------------------------------------------------------- figure
def plot_choice_temperature(pooled: pd.DataFrame, ax=None):
    """E-bike share by hourly temperature vs a 15-20 °C hour (pp, 95% CI), members and casual riders."""
    import matplotlib.pyplot as plt
    from src.utils.plots import CASUAL, MEMBER, PAL
    terms = ["t-15", "t-10", "t-5", "t+0", "t+5", "t+10", "ref", "t+20", "t+25", "t+30"]
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(terms))
    for j, (rider, col) in enumerate([("member", MEMBER), ("casual", CASUAL)]):
        q = pooled[pooled.rider == rider].set_index("term")
        b = np.array([0.0 if t == "ref" else q.coef_pp.get(t, np.nan) for t in terms])
        s = np.array([0.0 if t == "ref" else q.se_day.get(t, np.nan) for t in terms])
        ax.errorbar(x + (j - 0.5) * 0.12, b, yerr=1.96 * s, color=col, marker="o", ms=4, lw=1.4,
                    label=f"{rider} riders")
    ax.axhline(0, color=PAL["ink2"], lw=0.8)
    ax.set_xticks(x, ["15 to 20 (ref)" if t == "ref" else TERM_LABELS[t].replace(" °C", "") for t in terms],
                  rotation=45, ha="right", fontsize=8)
    ax.set_xlabel("hourly temperature (°C)")
    ax.set_ylabel("e-bike share vs a 15-20 °C hour (pp)")
    ax.set_title("E-bike share of departures by temperature, 2021-2026")
    ax.legend(fontsize=8)
    return ax


# --------------------------------------------------------------------------------------------------- run
def choice(c, out):
    """Fit the choice model per year and rider type, pool over years and write both tables."""
    register_weather(c)
    rows = []
    for y in YEARS:
        t0 = time.time()
        rows += fit_choice(choice_cells(c, y), y)
        print(y, f"{time.time() - t0:.0f}s", flush=True)
    coefs = pd.DataFrame(rows)
    coefs.to_csv(out / "choice_coefs_by_year.csv", index=False)
    pooled = pool(coefs)
    pooled.to_csv(out / "choice_pooled.csv", index=False)
    print(pooled[pooled.term.isin(["t-5", "t+0", "rain_0.5-2", "rain_2+", "snow"])].round(2).to_string(index=False))


def main():
    """Run the choice model and write its tables."""
    choice(connect(), paths.out(3))


if __name__ == "__main__":
    main()
