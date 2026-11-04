"""RQ2, wind: how much a head- or tailwind changes a Divvy ride. The design and its formulas are in results.ipynb, 7.2.

Ride time: log duration on the headwind component, with fixed effects for the directed station pair and the date-hour,
one regression per year x bike x rider (SE clustered by date), pooled over years by inverse variance. Variants: the
wind of the same hour one week later (placebo) and 1 m/s bins of the headwind (shape).

Run from the repository root:  python -m src.models.rq2_wind [--rebuild]   (~5 min, outputs in data/processed/rq2_wind/)
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from src.data import divvy
from src.data.trip_tables import POST2020
from src.data.weather_loop import OUT as WEATHER
from src.models.fixed_effects import demean, drop_singletons, ivw, ols_cluster
from src.utils import paths
from src.utils.geo import bearing_sql, hav_sql

OUT = paths.RQ[2]
S2S = OUT / "raw" / "trips_s2s.parquet"
ERA5 = WEATHER["era5"]

YEARS = range(2013, 2027)
GROUPS = [("classic", "member", 2013), ("classic", "casual", 2013),       # (bike, rider, first year)
          ("ebike", "member", 2020), ("ebike", "casual", 2020)]
MIN_TRIPS = 20_000                                                         # skip thinner year x group cells

HEAD_BINS = [k for k in range(-9, 10) if k != 0]
SPECS = {"main": ["head"], "placebo": ["head_p"], "bins": [f"b{k}" for k in HEAD_BINS]}

# ------------------------------------------------------------------------------------------------- sample
SAMPLE_SQL = """month BETWEEN 4 AND 10 AND hour(started_at) BETWEEN 6 AND 22
    AND skey IS NOT NULL AND ekey IS NOT NULL AND skey <> ekey AND km BETWEEN 1 AND 10
    AND dur_s BETWEEN 60 AND 7200 AND dur_s / 60 < 4 * km + 20"""


def build_s2s(c, out=S2S) -> pd.DataFrame:
    """Write the station-to-station trip table; return trips and medians by year x bike x rider.

    c: connection from divvy.con() (views trips, stations, station_ids). Up to 2020-07-12 the harmonised trips are
    read directly, afterwards tables/trips_post2020.parquet (same canonical coordinates for distance and bearing)."""
    paths.ensure(out.parent)
    c.execute(f"""
    COPY (
      WITH t AS (
        SELECT t.started_at,
               CASE WHEN t.era = 'pre2020' THEN t.duration_s_reported ELSE t.duration_s END AS dur_s, t.rider,
               CASE WHEN t.rideable_type = 'electric_bike' THEN 'ebike' ELSE 'classic' END AS bike,
               s.station_key AS skey, e.station_key AS ekey, t.year, t.month
        FROM trips t {divvy.STATION_KEY_JOIN}
        WHERE t.started_at < TIMESTAMP '2020-07-13' AND t.month BETWEEN 4 AND 10 AND t.rider IS NOT NULL),
      pre AS (
        SELECT t.started_at, t.dur_s::FLOAT AS dur_s, t.rider, t.bike, t.skey, t.ekey,
               ({hav_sql('a.lat', 'a.lng', 'b.lat', 'b.lng')})::FLOAT AS km,
               ({bearing_sql('a.lat', 'a.lng', 'b.lat', 'b.lng')})::FLOAT AS bear, t.year, t.month
        FROM t JOIN stations a ON a.station_key = t.skey JOIN stations b ON b.station_key = t.ekey
        WHERE NOT a.is_test AND NOT b.is_test AND NOT a.is_public_rack AND NOT b.is_public_rack)
      SELECT started_at, dur_s, rider, bike, skey, ekey, km, bear, year, month FROM pre WHERE {SAMPLE_SQL}
      UNION ALL
      SELECT started_at, dur_s, rider, bike, skey, ekey, km, bear_st AS bear, year, month
      FROM (SELECT *, dist_st_km AS km FROM read_parquet('{POST2020}'))
      WHERE bike <> 'scooter' AND NOT s_rack AND NOT e_rack AND {SAMPLE_SQL}
      ORDER BY started_at
    ) TO '{out}' (FORMAT parquet, COMPRESSION zstd)""")
    return c.sql(f"""SELECT year, bike, rider, count(*) n, median(dur_s) med_s, median(km) med_km FROM '{out}'
                     GROUP BY ALL ORDER BY ALL""").df()


# ------------------------------------------------------------------------------------------------- ride time
def load_trips(c, year: int, bike: str, rider: str, s2s=S2S, weather=ERA5) -> pd.DataFrame:
    """One year x bike x rider of the trip table with the headwind of the start hour (head) and of the same hour one
    week later (head_p, placebo). Trips without a placebo hour (last week of the weather table) drop out."""
    return c.sql(f"""
    WITH w AS (SELECT time_local hr, wind_speed_10m ws, wind_direction_10m wd FROM '{weather}')
    SELECT t.skey, t.ekey, epoch(date_trunc('hour', t.started_at))::BIGINT hr, ln(t.dur_s) ld,
           w.ws * cos(radians(t.bear - w.wd)) head, p.ws * cos(radians(t.bear - p.wd)) head_p
    FROM '{s2s}' t JOIN w ON w.hr = date_trunc('hour', t.started_at)
    JOIN w p ON p.hr = date_trunc('hour', t.started_at) + INTERVAL 7 DAY
    WHERE t.year = {year} AND t.bike = '{bike}' AND t.rider = '{rider}'""").df()


def add_bins(d: pd.DataFrame) -> pd.DataFrame:
    """Indicators of head rounded to the nearest m/s (clipped to -9..9), in place."""
    k = np.clip(np.round(d["head"].to_numpy()), -9, 9)
    for b in HEAD_BINS:
        d[f"b{b}"] = (k == b).astype(float)
    return d


def within_route(d: pd.DataFrame, cols, maxit: int = 80, tol: float = 1e-6):
    """Drop singleton pairs and hours, then absorb FE(directed pair) and FE(date-hour) from d[cols].

    Returns (kept rows, demeaned matrix, date cluster codes). `hr` is the epoch of the naive local hour, so
    hr // 86400 is the local date."""
    pair = pd.factorize(d.skey + "|" + d.ekey)[0]
    hour = pd.factorize(d.hr)[0]
    keep = drop_singletons([pair, hour])
    d = d[keep]
    Z = demean(d[cols].to_numpy(float), [pd.factorize(pair[keep])[0], pd.factorize(hour[keep])[0]], maxit=maxit, tol=tol)
    return d, Z, pd.factorize(d.hr.to_numpy() // 86400)[0]


def fit_slowdown(d: pd.DataFrame, specs=SPECS) -> list[dict]:
    """Every spec of the ride-time model on one year x bike x rider (d from load_trips + add_bins)."""
    cols = sorted({x for v in specs.values() for x in v})
    d, Z, cl = within_route(d, ["ld"] + cols)
    pos = {x: j + 1 for j, x in enumerate(cols)}
    info = dict(n=len(d), med_dur=float(np.exp(d.ld.median())))
    out = []
    for spec, xs in specs.items():
        b, V = ols_cluster(Z[:, 0], Z[:, [pos[x] for x in xs]], cl)
        out.append(dict(spec=spec, terms=list(xs), b=b, V=V, **info))
    return out


def by_year_table(fits: list[dict]) -> pd.DataFrame:
    """One row per bike x rider x year x spec x term, in % per unit."""
    return pd.DataFrame([dict(bike=r["bike"], rider=r["rider"], year=r["year"], spec=r["spec"], term=t,
                              pct_per_unit=100 * r["b"][i], se=100 * np.sqrt(r["V"][i, i]), n=r["n"],
                              med_dur_s=r["med_dur"])
                         for r in fits for i, t in enumerate(r["terms"])])


def pool_fits(fits: list[dict]) -> pd.DataFrame:
    """Inverse-variance pooling over years, with Cochran's Q."""
    rows = []
    for (bike, rider, spec), g in pd.DataFrame(fits).groupby(["bike", "rider", "spec"]):
        bp, Vp, Q, df = ivw(list(g.b), list(g.V))
        for i, t in enumerate(g.terms.iloc[0]):
            se = np.sqrt(Vp[i, i])
            rows.append(dict(bike=bike, rider=rider, spec=spec, term=t, pct_per_unit=100 * bp[i], se=100 * se,
                             lo95=100 * (bp[i] - 1.96 * se), hi95=100 * (bp[i] + 1.96 * se), Q=Q, Q_df=df,
                             n=int(g.n.sum())))
    return pd.DataFrame(rows)


def summary_table(pooled: pd.DataFrame) -> pd.DataFrame:
    """The headline numbers in one small table: ride-time slopes and the placebo, pooled over years."""
    p = pooled.query("spec=='main' or (spec=='placebo' and bike=='classic')")
    p = p.sort_values(["spec", "bike", "rider"], ascending=[True, True, False])
    return pd.DataFrame(dict(quantity=np.where(p.spec == "main", "ride time, % per m/s of headwind",
                                               "ride time, placebo (next week's wind)"),
                             group=p.bike + ", " + p.rider, estimate=p.pct_per_unit, lo95=p.lo95,
                             hi95=p.hi95)).round(3).reset_index(drop=True)


# ------------------------------------------------------------------------------------------------- figures
SHOWN = [(("classic", "member"), "blue", "classic bike, members"),
         (("classic", "casual"), "aqua", "classic bike, casual riders"),
         (("ebike", "member"), "orange", "e-bike, members")]


def plot_symmetry(pooled: pd.DataFrame, ax=None):
    """Ride-time change by 1 m/s bin of wind along the trip (pooled over years), with the placebo slope."""
    import matplotlib.pyplot as plt
    from src.utils.plots import PAL
    ax = ax or plt.subplots(figsize=(6.5, 4.2))[1]
    for (bike, rider), col, lab in SHOWN:
        b = pooled.query(f"spec=='bins' and bike=='{bike}' and rider=='{rider}'").copy()
        b["x"] = b.term.str[1:].astype(int)
        b = pd.concat([b, pd.DataFrame([dict(x=0, pct_per_unit=0.0, lo95=0.0, hi95=0.0)])]).sort_values("x")
        b = b[b.x.abs() <= 8]
        ax.fill_between(b.x, b.lo95, b.hi95, color=PAL[col], alpha=0.18, lw=0)
        ax.plot(b.x, b.pct_per_unit, "-o", color=PAL[col], ms=3.5, lw=1.8, label=lab)
    pp = pooled.query("spec=='placebo' and bike=='classic' and rider=='member'").iloc[0]
    xs = np.arange(-8, 9)
    ax.plot(xs, pp.pct_per_unit * xs, ":", color=PAL["gray"], lw=1.6, label="placebo: next week's wind (members)")
    ax.axhline(0, color=PAL["ink2"], lw=0.6)
    ax.axvline(0, color=PAL["ink2"], lw=0.6)
    ax.set(xlabel="wind along the trip (m/s)   <- tailwind | headwind ->", ylabel="change in ride time (%)",
           ylim=(-5, 5.5), xlim=(-8.5, 8.5), title="Ride time vs wind, same route, same hour")
    ax.legend(fontsize=7.5, loc="upper left")
    return ax


def plot_by_year(by_year: pd.DataFrame, ax=None):
    """Main slope by year with 95% CIs."""
    import matplotlib.pyplot as plt
    from src.utils.plots import PAL
    ax = ax or plt.subplots(figsize=(5, 3.5))[1]
    for (bike, rider), col, lab in SHOWN:
        q = by_year.query(f"spec=='main' and bike=='{bike}' and rider=='{rider}'")
        ax.errorbar(q.year, q.pct_per_unit, yerr=1.96 * q.se, fmt="-o", color=PAL[col], ms=3, lw=1.2, capsize=0,
                    label=lab)
    ax.set(ylim=(0, 0.6), ylabel="% longer ride per m/s of headwind", title="Slope by year",
           xticks=[2013, 2016, 2019, 2022, 2025])
    ax.legend(fontsize=7.5)
    return ax


# ------------------------------------------------------------------------------------------------- run
T0 = time.time()


def log(msg):
    """Print a message with the seconds since the start."""
    print(f"[{time.time() - T0:5.0f}s] {msg}", flush=True)


def step_trip_table(rebuild: bool):
    """Build the station-to-station trip table unless it exists (or rebuild is True)."""
    if S2S.exists() and not rebuild:
        log(f"trip table: reusing {S2S}")
        return
    c = divvy.con(memory_limit="4GB", threads=3, fresh=True)
    c.execute(f"SET temp_directory='{S2S.parent / 'duckdb_tmp'}'")      # the final sort may spill
    summary = build_s2s(c)
    log(f"trip table: {summary.n.sum():,} trips -> {S2S}")


def step_ride_time():
    """Fit the ride-time model per year x bike x rider, pool over years and write both tables."""
    c = divvy.duck(memory_limit="4GB", threads=3)
    fits = []
    for bike, rider, first in GROUPS:
        for y in range(first, max(YEARS) + 1):
            d = load_trips(c, y, bike, rider)
            if len(d) < MIN_TRIPS:
                continue
            res = fit_slowdown(add_bins(d))
            fits += [dict(r, bike=bike, rider=rider, year=y) for r in res]
            log(f"ride time {bike} {rider} {y}: n={res[0]['n']:,}, {100 * res[0]['b'][0]:.3f}% per m/s")
    by_year_table(fits).to_csv(paths.out(2) / "slowdown_by_year.csv", index=False)
    pooled = pool_fits(fits)
    pooled.to_csv(paths.out(2) / "slowdown_pooled.csv", index=False)
    print(pooled.query("spec!='bins'").round(3).to_string())


def main(rebuild: bool = False):
    """Trip table first, then the ride-time models."""
    step_trip_table(rebuild)
    step_ride_time()
    log("done")


if __name__ == "__main__":
    main(rebuild="--rebuild" in sys.argv[1:])
