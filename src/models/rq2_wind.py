"""RQ2, wind: how much a head- or tailwind changes a Divvy ride. The design is in results.ipynb, 7.2.

Log ride time on the headwind component, with fixed effects for the directed station pair and the date-hour, one
regression per year x bike x rider (SE clustered by date), pooled over years by inverse variance. Variants: the wind of
the same hour one week later (placebo) and 1 m/s bins of the headwind (shape).

Run from the repository root:  python -m src.models.rq2_wind   (~3 min, outputs in data/processed/rq2_wind/)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.panels.trip_tables import SLIM
from src.data.weather import weather_loop
from src.models.fixed_effects import demean, drop_singletons, ivw, ols_cluster
from src.utils import paths

YEARS = range(2021, 2026)                                                  # 2025: April and May only
GROUPS = [("classic", "member"), ("classic", "casual"), ("ebike", "member"), ("ebike", "casual")]
MIN_TRIPS = 20_000                                                         # skip thinner year x group cells
HEAD_BINS = [k for k in range(-9, 10) if k != 0]
SPECS = {"main": ["head"], "placebo": ["head_p"], "bins": [f"b{k}" for k in HEAD_BINS]}


def sample(year: int) -> pd.DataFrame:
    """Station-to-station trips of one year that make a fair route comparison: classic bikes or e-bikes between two
    different docking stations 1-10 km apart, April-October, 06-22 h, without a long detour."""
    t = pd.read_parquet(SLIM, filters=[("year", "=", year)])
    keep = ((t.bike != "scooter") & ~t.s_rack & ~t.e_rack & t.month.between(4, 10)
            & t.started_at.dt.hour.between(6, 22) & t.skey.notna() & t.ekey.notna() & (t.skey != t.ekey)
            & t.km.between(1, 10) & t.dur_s.between(60, 7200) & (t.dur_s / 60 < 4 * t.km + 20))
    return t[keep]


def with_wind(t: pd.DataFrame, w: pd.DataFrame) -> pd.DataFrame:
    """Trips with the headwind of their start hour (head) and of the same hour one week later (head_p, the placebo).
    w: hourly weather with columns hr, ws (wind speed) and wd (direction it blows from)."""
    d = t.assign(hr=t.started_at.dt.floor("h")).merge(w, on="hr")
    d = d.merge(w.assign(hr=w.hr - pd.Timedelta(days=7)), on="hr", suffixes=("", "_p"))
    d["head"] = d.ws * np.cos(np.radians(d.bear - d.wd))
    d["head_p"] = d.ws_p * np.cos(np.radians(d.bear - d.wd_p))
    d["ld"] = np.log(d.dur_s.astype(float))
    d["hr"] = d.hr.astype("datetime64[s]").astype("int64")                  # seconds, so hr // 86400 is the date
    return d[["skey", "ekey", "hr", "ld", "head", "head_p"]]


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
    """Fit the models year by year and write the pooled table."""
    w = weather_loop.load()[["time_local", "wind_speed_10m", "wind_direction_10m"]].set_axis(["hr", "ws", "wd"], axis=1)
    fits = []
    for y in YEARS:
        s = sample(y)
        for bike, rider in GROUPS:
            d = with_wind(s[(s.bike == bike) & (s.rider == rider)], w)
            if len(d) >= MIN_TRIPS:
                fits += [dict(r, bike=bike, rider=rider, year=y) for r in fit(d)]
    pooled = pool_fits(fits)
    pooled.to_csv(paths.out(2) / "slowdown_pooled.csv", index=False)
    print(summary_table(pooled).to_string())


if __name__ == "__main__":
    main()
