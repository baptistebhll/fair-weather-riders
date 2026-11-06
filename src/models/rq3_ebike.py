"""RQ3: do cold and rain push Divvy riders from classic bikes onto e-bikes? The design is in results.ipynb, 7.3.

E-bike share of the departures in a cell (docking station x date x hour x weekend x rider) on weather bins of that hour,
with station x hour x weekend and month fixed effects, weighted by departures. One regression per year and rider type,
SE clustered by date, pooled by inverse variance.

Run from the repository root:  python -m src.models.rq3_ebike       (~2 min, outputs in data/processed/rq3_ebike/)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.panels.trip_tables import SLIM
from src.data.weather import weather_loop
from src.models.fixed_effects import demean, ivw, ols_cluster
from src.utils import paths

YEARS = [2021, 2022, 2023, 2024, 2025]        # 2025: January to May
TBINS = [-15, -10, -5, 0, 5, 10, 20, 25, 30]  # 5 C bins of hourly temperature, ref 15-20 C; -15 = below -10 C
TERMS = [f"t{b:+d}" for b in TBINS] + ["rain_0.1-0.5", "rain_0.5-2", "rain_2+", "snow"]


def cells(year: int, w: pd.DataFrame) -> pd.DataFrame:
    """Departure cells of one year (docking station k x date sd x hour hr x weekend x rider: departures dep, of which
    e-bikes dep_e) with the weather of their hour. Hours 06-23, so a cell's date is its service day.
    w: hourly weather with columns time_local, t (C), r (rain mm/h) and s (snowfall)."""
    cols = ["started_at", "month", "rider", "bike", "skey", "s_rack"]
    d = pd.read_parquet(SLIM, filters=[("year", "=", year)], columns=cols)
    d = d[d.skey.notna() & ~d.s_rack & d.bike.isin(["classic", "ebike"]) & d.started_at.dt.hour.between(6, 23)]
    t = d.started_at
    d = d.assign(k=d.skey, sd=t.dt.normalize(), hr=t.dt.hour, wkend=t.dt.dayofweek >= 5, ebike=d.bike == "ebike")
    x = d.groupby(["k", "sd", "hr", "month", "wkend", "rider"], dropna=False, observed=True).agg(
        dep=("ebike", "size"), dep_e=("ebike", "sum")).reset_index()
    x["time_local"] = x.sd + pd.to_timedelta(x.hr, unit="h")
    return x.merge(w, on="time_local")


def feats(d: pd.DataFrame) -> pd.DataFrame:
    """Weather indicator columns (TERMS) from columns t (C), r (rain mm/h) and s (snowfall)."""
    tb = np.clip(np.floor(d.t / 5) * 5, -15, 30)
    F = {f"t{b:+d}": tb == b for b in TBINS}
    F |= {"rain_0.1-0.5": d.r.between(0.1, 0.5, "left"), "rain_0.5-2": d.r.between(0.5, 2, "left"), "rain_2+": d.r >= 2,
          "snow": d.s > 0}
    return pd.DataFrame(F).astype(float)


def fit(d: pd.DataFrame, year: int) -> list[dict]:
    """One weighted regression of the e-bike share on the weather bins per rider type; coefficients in pp."""
    F = feats(d)
    rows = []
    for rider, s in d.groupby("rider"):
        w = s.dep.to_numpy(float)
        X = F.loc[s.index]
        X = X.loc[:, (X.to_numpy() * w[:, None]).sum(0) > 0]          # bins that never occur in that year
        fe = s.groupby(["k", "hr", "wkend"], sort=False, observed=True).ngroup().to_numpy()
        M = demean(np.column_stack([(s.dep_e / s.dep).to_numpy(float), X.to_numpy()]), [fe, s.month.to_numpy()], w)
        b, V = ols_cluster(M[:, 0], M[:, 1:], pd.factorize(s.sd)[0], w)
        rows += [dict(year=year, rider=rider, term=t, b=100 * b[i], se=100 * np.sqrt(V[i, i])) for i, t in enumerate(X.columns)]
    return rows


def pool(coefs: pd.DataFrame) -> pd.DataFrame:
    """Inverse-variance pooling of the yearly coefficients per rider x term, with a 95% CI."""
    rows = []
    for (rider, term), g in coefs.groupby(["rider", "term"]):
        b, V, _, _ = ivw(g.b.to_numpy()[:, None], (g.se.to_numpy() ** 2)[:, None, None])
        se = np.sqrt(V[0, 0])
        rows.append(dict(rider=rider, term=term, pp=b[0], lo=b[0] - 1.96 * se, hi=b[0] + 1.96 * se))
    return pd.DataFrame(rows)


def summary(pooled: pd.DataFrame) -> pd.DataFrame:
    """E-bike share against a mild dry hour, in percentage points, for the bins of the main results."""
    t = pooled.assign(effect=pooled.apply(lambda r: f"{r.pp:+.1f} [{r.lo:.1f}, {r.hi:.1f}]", axis=1))
    return t.pivot(index="term", columns="rider", values="effect").reindex(["t-5", "t+0", "rain_0.5-2", "rain_2+", "snow"])


def plot_temperature(pooled: pd.DataFrame):
    """E-bike share by hourly temperature vs a 15-20 °C hour (pp, 95% CI), members and casual riders."""
    import matplotlib.pyplot as plt
    from src.utils.plots import CASUAL, MEMBER, PAL
    ax = plt.subplots(figsize=(7, 4))[1]
    for rider, col in [("member", MEMBER), ("casual", CASUAL)]:
        q = pooled[(pooled.rider == rider) & pooled.term.str.startswith("t")].copy()
        q["x"] = q.term.str[1:].astype(int) + 2.5
        q = q.sort_values("x")
        ax.errorbar(q.x, q.pp, yerr=[q.pp - q.lo, q.hi - q.pp], color=col, marker="o", ms=4, lw=1.4, label=f"{rider} riders")
    ax.axhline(0, color=PAL["ink2"], lw=0.8)
    ax.set(xlabel="hourly temperature (°C, bin centre)", ylabel="e-bike share vs a 15-20 °C hour (pp)",
           title="E-bike share of departures by temperature")
    ax.legend(fontsize=8)
    return ax


def main():
    """Fit the choice model per year and rider type, pool over years and write the table."""
    w = weather_loop.load().rename(columns={"temperature_2m": "t", "rain": "r", "snowfall": "s"})
    w = w[["time_local", "t", "r", "s"]]
    pooled = pool(pd.DataFrame([r for y in YEARS for r in fit(cells(y, w), y)]))
    pooled.to_csv(paths.out(3) / "choice_pooled.csv", index=False)
    print(summary(pooled).to_string())


if __name__ == "__main__":
    main()
