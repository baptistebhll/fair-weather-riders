"""RQ3: do cold and rain push Divvy riders from classic bikes onto e-bikes? The design was in the P2 results.ipynb, 7.3.

A first, descriptive look. The e-bike share of departures in each kind of hour (temperature, rain, snow) is compared
with a mild dry hour of the same year, per rider type, then averaged over the years.

Run from the repository root:  python -m src.models.rq3_ebike       (outputs in data/processed/rq3_ebike/)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.panels.trip_tables import SLIM
from src.data.weather import weather_loop
from src.utils import paths

YEARS = [2021, 2022, 2023, 2024, 2025]            # 2025: January to May
TBINS = [-15, -10, -5, 0, 5, 10, 15, 20, 25, 30]  # 5 C bins of hourly temperature; -15 = below -10 C
TERMS = [f"t{b:+d}" for b in TBINS] + ["rain_0.1-0.5", "rain_0.5-2", "rain_2+", "snow"]
REF = "t+15"                                      # a mild dry hour, 15-20 C


def cells(year: int, w: pd.DataFrame) -> pd.DataFrame:
    """Departures from docking stations per hour and rider type (dep, of which e-bikes dep_e) in one year, hours 06-23,
    with the weather of that hour. w: hourly weather with columns time_local, t (C), r (rain mm/h) and s (snowfall)."""
    cols = ["started_at", "rider", "bike", "skey", "s_rack"]
    d = pd.read_parquet(SLIM, filters=[("year", "=", year)], columns=cols)
    d = d[d.skey.notna() & ~d.s_rack & d.bike.isin(["classic", "ebike"]) & d.started_at.dt.hour.between(6, 23)]
    d = d.assign(time_local=d.started_at.dt.floor("h"), ebike=d.bike == "ebike")
    x = d.groupby(["time_local", "rider"], observed=True).agg(dep=("ebike", "size"), dep_e=("ebike", "sum")).reset_index()
    return x.merge(w, on="time_local")


def feats(d: pd.DataFrame) -> pd.DataFrame:
    """One True/False column per entry of TERMS. Temperature bins only hold dry hours, so they don't mix cold and rain."""
    dry = (d.r < 0.1) & (d.s == 0)
    tb = np.clip(np.floor(d.t / 5) * 5, -15, 30)
    F = {f"t{b:+d}": dry & (tb == b) for b in TBINS}
    F |= {"rain_0.1-0.5": d.r.between(0.1, 0.5, "left"), "rain_0.5-2": d.r.between(0.5, 2, "left"), "rain_2+": d.r >= 2,
          "snow": d.s > 0}
    return pd.DataFrame(F)


def shares(d: pd.DataFrame, year: int) -> pd.DataFrame:
    """Departures and e-bike departures per rider type and weather term in one year."""
    F = feats(d)
    rows = []
    for term in TERMS:
        g = d[F[term]].groupby("rider", as_index=False, observed=True)[["dep", "dep_e"]].sum()
        rows.append(g.assign(year=year, term=term))
    return pd.concat(rows)


def pool(t: pd.DataFrame) -> pd.DataFrame:
    """E-bike share against a mild dry hour of the same year (pp), then averaged over years, weighted by departures."""
    t = t.assign(share=100 * t.dep_e / t.dep)
    ref = t[t.term == REF][["year", "rider", "share"]].rename(columns={"share": "ref"})
    t = t.merge(ref, on=["year", "rider"])
    t["weighted"] = (t.share - t.ref) * t.dep
    g = t.groupby(["rider", "term"], as_index=False)[["weighted", "dep"]].sum()
    return g.assign(pp=g.weighted / g.dep)[["rider", "term", "pp", "dep"]]


def summary(pooled: pd.DataFrame) -> pd.DataFrame:
    """E-bike share against a mild dry hour, in percentage points, for the bins of the main results."""
    t = pooled.pivot(index="term", columns="rider", values="pp")
    return t.reindex(["t-5", "t+0", "rain_0.5-2", "rain_2+", "snow"]).round(1)


def plot_temperature(pooled: pd.DataFrame):
    """E-bike share by hourly temperature vs a 15-20 °C dry hour (pp), members and casual riders."""
    import matplotlib.pyplot as plt
    from src.utils.plots import CASUAL, MEMBER, PAL
    ax = plt.subplots(figsize=(7, 4))[1]
    for rider, col in [("member", MEMBER), ("casual", CASUAL)]:
        q = pooled[(pooled.rider == rider) & pooled.term.str.startswith("t")].copy()
        q["x"] = q.term.str[1:].astype(int) + 2.5
        q = q.sort_values("x")
        ax.plot(q.x, q.pp, color=col, marker="o", ms=4, lw=1.4, label=f"{rider} riders")
    ax.axhline(0, color=PAL["ink2"], lw=0.8)
    ax.set(xlabel="hourly temperature (°C, bin centre), dry hours", ylabel="e-bike share vs a 15-20 °C hour (pp)",
           title="E-bike share of departures by temperature")
    ax.legend(fontsize=8)
    return ax


def main():
    """Compute the shares per year and rider type, average over years and write the table."""
    w = weather_loop.load().rename(columns={"temperature_2m": "t", "rain": "r", "snowfall": "s"})
    w = w[["time_local", "t", "r", "s"]]
    pooled = pool(pd.concat([shares(cells(y, w), y) for y in YEARS]))
    pooled.to_csv(paths.out(3) / "choice_pooled.csv", index=False)
    print(summary(pooled).to_string())


if __name__ == "__main__":
    main()
