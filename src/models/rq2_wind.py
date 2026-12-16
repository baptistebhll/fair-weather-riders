"""RQ2, wind: how much a head- or tailwind changes a Divvy ride. The design is in results.ipynb, section 7.4.

A first, descriptive look. Each trip's log ride time is compared with the mean of its route (directed station pair),
and these gaps are averaged per 1 m/s bin of headwind. The placebo does the same with the wind one week later.

Run from the repository root:  python -m src.models.rq2_wind   (outputs in data/processed/rq2_wind/)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.panels.trip_tables import SLIM
from src.data.weather import weather_loop
from src.utils import paths

YEARS = range(2021, 2026)                                                  # 2025: April and May only
GROUPS = [("classic", "member"), ("classic", "casual"), ("ebike", "member"), ("ebike", "casual")]
MIN_TRIPS = 20_000                                                         # skip thinner year x group cells
SPECS = {"main": "head", "placebo": "head_p"}


def sample(year: int) -> pd.DataFrame:
    """Station-to-station trips of one year that make a fair route comparison: classic bikes or e-bikes between two
    different docking stations 1-10 km apart, April-October, 06-22 h, without a long detour."""
    t = pd.read_parquet(SLIM, filters=[("year", "=", year)])
    keep = ((t.bike != "scooter") & ~t.s_rack & ~t.e_rack & t.month.between(4, 10)
            & t.started_at.dt.hour.between(6, 22) & t.skey.notna() & t.ekey.notna() & (t.skey != t.ekey)
            & t.km.between(1, 10) & t.dur_s.between(60, 7200) & (t.dur_s / 60 < 4 * t.km + 20))
    return t[keep]


def with_wind(t: pd.DataFrame, w: pd.DataFrame) -> pd.DataFrame:
    """Trips with the headwind of their start hour (head), of the same hour one week later (head_p, the placebo), and
    the gap between their log ride time and the mean of their route (dev).
    w: hourly weather with columns hr, ws (wind speed) and wd (direction it blows from)."""
    d = t.assign(hr=t.started_at.dt.floor("h")).merge(w, on="hr")
    d = d.merge(w.assign(hr=w.hr - pd.Timedelta(days=7)), on="hr", suffixes=("", "_p"))
    d["head"] = d.ws * np.cos(np.radians(d.bear - d.wd))
    d["head_p"] = d.ws_p * np.cos(np.radians(d.bear - d.wd_p))
    d["ld"] = np.log(d.dur_s.astype(float))
    d["dev"] = d.ld - d.groupby(["skey", "ekey"], observed=True).ld.transform("mean")
    return d[["dev", "head", "head_p"]]


def by_bin(d: pd.DataFrame, wind: str) -> pd.DataFrame:
    """Sum and count of dev per 1 m/s bin of the column `wind`; bins past +-9 m/s are grouped."""
    bins = d[wind].round().clip(-9, 9).astype(int).rename("bin")
    return d.groupby(bins).dev.agg(total="sum", n="size").reset_index()


def pool(bins: pd.DataFrame) -> pd.DataFrame:
    """Years together: the mean gap of every bin against the no-wind bin, in % of ride time (pct)."""
    keys = ["bike", "rider", "spec"]
    t = bins.groupby(keys + ["bin"], as_index=False)[["total", "n"]].sum()
    t["mean"] = t.total / t.n
    t = t.merge(t[t.bin == 0][keys + ["mean"]].rename(columns={"mean": "no_wind"}), on=keys)
    t["pct"] = 100 * (t["mean"] - t.no_wind)
    return t[keys + ["bin", "pct", "n"]]


def summary_table(table: pd.DataFrame) -> pd.DataFrame:
    """Ride-time change against no wind (%) at 5 m/s of tailwind and headwind, and the placebo, by bike and rider."""
    index = ["bike", "rider"]
    main = table[table.spec == "main"].pivot(index=index, columns="bin", values="pct")[[-5, 5]]
    main.columns = ["5 m/s tailwind", "5 m/s headwind"]
    placebo = table[table.spec == "placebo"].pivot(index=index, columns="bin", values="pct")[5].rename("placebo headwind")
    return main.join(placebo).round(2)


def plot_symmetry(table: pd.DataFrame):
    """Ride-time change by 1 m/s bin of wind along the trip."""
    import matplotlib.pyplot as plt
    from src.utils.plots import PAL
    ax = plt.subplots(figsize=(7, 4))[1]
    for (bike, rider), col in [(("classic", "member"), "blue"), (("classic", "casual"), "aqua"), (("ebike", "member"), "orange")]:
        b = table[(table.spec == "main") & (table.bike == bike) & (table.rider == rider) & (table.bin.abs() <= 8)]
        b = b.sort_values("bin")
        ax.plot(b.bin, b.pct, "-o", color=PAL[col], ms=3.5, lw=1.8, label=f"{bike}, {rider}")
    ax.axhline(0, color=PAL["ink2"], lw=0.6)
    ax.axvline(0, color=PAL["ink2"], lw=0.6)
    ax.set(xlabel="wind along the trip (m/s)   <- tailwind | headwind ->", ylabel="change in ride time (%)",
           title="Ride time vs wind, same route")
    ax.legend(fontsize=8)
    return ax


def main():
    """Average the trips year by year and write the table."""
    w = weather_loop.load()[["time_local", "wind_speed_10m", "wind_direction_10m"]].set_axis(["hr", "ws", "wd"], axis=1)
    rows = []
    for y in YEARS:
        s = sample(y)
        for bike, rider in GROUPS:
            d = with_wind(s[(s.bike == bike) & (s.rider == rider)], w)
            if len(d) >= MIN_TRIPS:
                rows += [by_bin(d, wind).assign(bike=bike, rider=rider, spec=spec) for spec, wind in SPECS.items()]
    table = pool(pd.concat(rows))
    table.to_csv(paths.out(2) / "slowdown_pooled.csv", index=False)
    print(summary_table(table).to_string())


if __name__ == "__main__":
    main()
