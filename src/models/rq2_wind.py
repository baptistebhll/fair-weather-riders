"""RQ2, wind: how much a head- or tailwind changes a Divvy ride. The design is in results.ipynb, 7.2.

Log ride time on the headwind component, with fixed effects for the directed station pair and the date-hour, one
regression per year x bike x rider (SE clustered by date), pooled over years by inverse variance. Variants: the wind of
the same hour one week later (placebo) and 1 m/s bins of the headwind (shape).

Run from the repository root:  python -m src.models.rq2_wind   (~3 min, outputs in data/processed/rq2_wind/)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.divvy import load
from src.data.panels.trip_tables import SLIM
from src.data.weather.weather_loop import OUT as ERA5
from src.models.fixed_effects import demean, drop_singletons, ivw, ols_cluster
from src.utils import paths

S2S = paths.RQ[2] / "trips_s2s.parquet"
YEARS = range(2021, 2026)                                                  # 2025: April and May only
GROUPS = [("classic", "member"), ("classic", "casual"), ("ebike", "member"), ("ebike", "casual")]
MIN_TRIPS = 20_000                                                         # skip thinner year x group cells
HEAD_BINS = [k for k in range(-9, 10) if k != 0]
SPECS = {"main": ["head"], "placebo": ["head_p"], "bins": [f"b{k}" for k in HEAD_BINS]}
SAMPLE_SQL = """bike <> 'scooter' AND NOT s_rack AND NOT e_rack AND month BETWEEN 4 AND 10
    AND hour(started_at) BETWEEN 6 AND 22 AND skey IS NOT NULL AND ekey IS NOT NULL AND skey <> ekey
    AND km BETWEEN 1 AND 10 AND dur_s BETWEEN 60 AND 7200 AND dur_s / 60 < 4 * km + 20"""


def build_s2s(c):
    """Write the station-to-station trips of the sample."""
    paths.out(2)
    c.execute(f"""COPY (SELECT started_at, dur_s, rider, bike, skey, ekey, bear, year FROM read_parquet('{SLIM}')
                  WHERE {SAMPLE_SQL}) TO '{S2S}' (FORMAT parquet, COMPRESSION zstd)""")


def load_trips(c, year: int, bike: str, rider: str) -> pd.DataFrame:
    """One year x bike x rider with the headwind of the start hour (head) and of the same hour one week later (head_p)."""
    return c.sql(f"""
    WITH w AS (SELECT time_local hr, wind_speed_10m ws, wind_direction_10m wd FROM '{ERA5}')
    SELECT t.skey, t.ekey, epoch(date_trunc('hour', t.started_at))::BIGINT hr, ln(t.dur_s) ld,
           w.ws * cos(radians(t.bear - w.wd)) head, p.ws * cos(radians(t.bear - p.wd)) head_p
    FROM '{S2S}' t JOIN w ON w.hr = date_trunc('hour', t.started_at)
    JOIN w p ON p.hr = date_trunc('hour', t.started_at) + INTERVAL 7 DAY
    WHERE t.year = {year} AND t.bike = '{bike}' AND t.rider = '{rider}'""").df()


def fit(d: pd.DataFrame) -> list[dict]:
    """Every spec of SPECS on one year x bike x rider, after absorbing FE(directed pair) and FE(date-hour)."""
    k = np.clip(np.round(d["head"].to_numpy()), -9, 9)
    d = d.assign(**{f"b{b}": (k == b).astype(float) for b in HEAD_BINS})
    pair, hour = pd.factorize(d.skey + "|" + d.ekey)[0], pd.factorize(d.hr)[0]
    keep = drop_singletons([pair, hour])
    d = d[keep]
    cols = sorted({x for v in SPECS.values() for x in v})
    Z = demean(d[["ld"] + cols].to_numpy(float), [pd.factorize(pair[keep])[0], pd.factorize(hour[keep])[0]], maxit=80, tol=1e-6)
    days = pd.factorize(d.hr.to_numpy() // 86400)[0]
    out = []
    for spec, xs in SPECS.items():
        b, V = ols_cluster(Z[:, 0], Z[:, [cols.index(x) + 1 for x in xs]], days)
        out.append(dict(spec=spec, terms=xs, b=b, V=V, n=len(d)))
    return out


def pool_fits(fits: list[dict]) -> pd.DataFrame:
    """Inverse-variance pooling over years; slopes in % per unit."""
    rows = []
    for (bike, rider, spec), g in pd.DataFrame(fits).groupby(["bike", "rider", "spec"]):
        bp, Vp, _, _ = ivw(list(g.b), list(g.V))
        for i, t in enumerate(g.terms.iloc[0]):
            se = np.sqrt(Vp[i, i])
            rows.append(dict(bike=bike, rider=rider, spec=spec, term=t, pct_per_unit=100 * bp[i],
                             lo95=100 * (bp[i] - 1.96 * se), hi95=100 * (bp[i] + 1.96 * se), n=int(g.n.sum())))
    return pd.DataFrame(rows)


def summary_table(pooled: pd.DataFrame) -> pd.DataFrame:
    """Ride-time slope per m/s of headwind and its placebo, by bike and rider."""
    t = pooled[pooled.spec != "bins"]
    t = t.assign(effect=t.apply(lambda r: f"{r.pct_per_unit:+.2f} [{r.lo95:+.2f}, {r.hi95:+.2f}]", axis=1))
    return t.pivot(index=["bike", "rider"], columns="spec", values="effect")[["main", "placebo"]]


def plot_symmetry(pooled: pd.DataFrame):
    """Ride-time change by 1 m/s bin of wind along the trip (pooled over years)."""
    import matplotlib.pyplot as plt
    from src.utils.plots import PAL
    ax = plt.subplots(figsize=(7, 4))[1]
    for (bike, rider), col in [(("classic", "member"), "blue"), (("classic", "casual"), "aqua"), (("ebike", "member"), "orange")]:
        b = pooled.query(f"spec=='bins' and bike=='{bike}' and rider=='{rider}'").copy()
        b["x"] = b.term.str[1:].astype(int)
        b = b[b.x.abs() <= 8].sort_values("x")
        ax.fill_between(b.x, b.lo95, b.hi95, color=PAL[col], alpha=0.18, lw=0)
        ax.plot(b.x, b.pct_per_unit, "-o", color=PAL[col], ms=3.5, lw=1.8, label=f"{bike}, {rider}")
    ax.axhline(0, color=PAL["ink2"], lw=0.6)
    ax.axvline(0, color=PAL["ink2"], lw=0.6)
    ax.set(xlabel="wind along the trip (m/s)   <- tailwind | headwind ->", ylabel="change in ride time (%)",
           title="Ride time vs wind, same route, same hour")
    ax.legend(fontsize=8)
    return ax


def main():
    """Build the sample, fit the models and write the pooled table."""
    build_s2s(load.con(memory_limit="4GB", threads=3, fresh=True))
    c = load.duck(memory_limit="4GB", threads=3)
    fits = []
    for bike, rider in GROUPS:
        for y in YEARS:
            d = load_trips(c, y, bike, rider)
            if len(d) >= MIN_TRIPS:
                fits += [dict(r, bike=bike, rider=rider, year=y) for r in fit(d)]
    pooled = pool_fits(fits)
    pooled.to_csv(paths.RQ[2] / "slowdown_pooled.csv", index=False)
    print(summary_table(pooled).to_string())


if __name__ == "__main__":
    main()
