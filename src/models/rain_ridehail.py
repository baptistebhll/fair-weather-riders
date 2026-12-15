"""Rain and ride-hail: the figures and tables of rain_ridehail_analysis.ipynb.

The estimates come from the event study in src/models/rq1_rain.py, which writes small CSV tables to
data/processed/rq1_rain/. `ensure()` runs it once if they are missing (about 1 min).
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.models import rq1_rain
from src.utils import paths, plots

OUT = paths.RQ[1]
NAMES = {"divvy": "Divvy", "rh": "Ride-hail"}
COLORS = {"divvy": plots.DIVVY, "rh": plots.RIDEHAIL}
TABLES = ["windows", "curves", "trips_moved", "substitution", "placebo_windows", "placebo_curves", "groups",
          "ridehail_ratios", "ridehail_ratio_curves", "end_windows", "end_curves"]
DIST_TABLES = ["dist_windows", "dist_curves", "dist_trips", "tips_windows", "tips_curves"]


def ensure(force: bool = False) -> None:
    """Run the event study if one of its tables is missing (or if force). The distance and tip tables need the
    distance-band download (portal_tnp links dist15); without it those sections are skipped."""
    if force or not all((OUT / f"{t}.csv").exists() for t in TABLES):
        rq1_rain.main()


def has_distance() -> bool:
    """True if the distance-band and tip tables exist."""
    return all((OUT / f"{t}.csv").exists() for t in DIST_TABLES)


def read(name: str) -> pd.DataFrame:
    """One table of the event study."""
    return pd.read_csv(OUT / f"{name}.csv")


def fmt(r) -> str:
    """'+7.5% [+4.2, +10.6]' from a row with pct, lo, hi."""
    return f"{r.pct:+.1f}% [{r.lo:+.1f}, {r.hi:+.1f}]"


def _zero(ax, axis="y"):
    (ax.axhline if axis == "y" else ax.axvline)(0, color=plots.PAL["ink3"], lw=0.8, zorder=1)


# --------------------------------------------------------------------------------------------------- 1. curves
def onset_curves():
    """Divvy and ride-hail around real rain onsets (left) and around fake onsets on dry days (right), same scale."""
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True, layout="constrained")
    n = read("windows").groupby("mode").onsets.max()
    rq1_rain.plot_curves(read("curves"), ax=axs[0],
                         title=f"Around rain onsets (Divvy {n['divvy']}, ride-hail {n['rh']} storms)")
    rq1_rain.plot_curves(read("placebo_curves"), ax=axs[1], title="Placebo: same clock time on dry days")
    axs[1].set_ylabel("")
    axs[1].get_legend().remove()
    return fig


def windows_table(placebo: bool = False) -> pd.DataFrame:
    """Effect per window after the onset, both modes, as text with 95% CIs."""
    W = read("placebo_windows" if placebo else "windows")
    W = W.assign(effect=W.apply(fmt, axis=1), mode=W["mode"].map(NAMES))
    T = W.pivot(index="window", columns="mode", values="effect").reindex([w[0] for w in rq1_rain.WINDOWS])
    n = W.groupby("mode").onsets.max()
    return T.rename(columns=lambda c: f"{c} ({n[c]} onsets)").rename_axis("minutes from onset")


# --------------------------------------------------------------------------------------------------- 2. trips
def trips_chart():
    """Trips lost by Divvy and gained by ride-hail per storm, 0 to 4 h after the onset, with 95% CIs."""
    T = read("trips_moved").set_index("mode").loc[["divvy", "rh"]]
    fig, ax = plt.subplots(figsize=(8, 2.4), layout="constrained")
    ax.set_axisbelow(True)
    y = np.arange(len(T))[::-1]
    for yi, (m, r) in zip(y, T.iterrows()):
        ax.barh(yi, r.trips, height=0.5, color=COLORS[m])
        ax.errorbar(r.trips, yi, xerr=[[r.trips - r.lo], [r.hi - r.trips]], color=plots.PAL["ink"], capsize=4, lw=1)
        ax.annotate(f"{r.trips:+,.0f} trips", (r.hi if r.trips > 0 else r.lo, yi), xytext=(8 if r.trips > 0 else -8, 0),
                    textcoords="offset points", ha="left" if r.trips > 0 else "right", va="center",
                    color=plots.PAL["ink"])
    ax.set_yticks(y, [f"{NAMES[m]}\n({int(r.onsets)} storms)" for m, r in T.iterrows()])
    ax.set_xlim(T.lo.min() * 2.4, T.hi.max() * 1.4)
    ax.grid(axis="y", visible=False)
    _zero(ax, "x")
    ax.set(xlabel="trips vs the same storm without rain, first 4 hours (mean per storm)",
           title=plots.headline("Trips lost and gained per storm"))
    return fig


def trips_table() -> pd.DataFrame:
    """Trips moved per storm, the expected trips without rain, and the share of the ride-hail gain."""
    T = read("trips_moved")
    out = pd.DataFrame({
        "trips vs no rain": T.trips.round(0).astype(int).values,
        "95% CI": [f"[{a:,.0f}, {b:,.0f}]" for a, b in zip(T.lo, T.hi)],
        "expected without rain": T.expected.round(0).astype(int).values,
        "change (%)": (100 * T.trips / T.expected).round(1).values,
        "storms": T.onsets.values,
    }, index=T["mode"].map(NAMES).values)
    return out


# --------------------------------------------------------------------------------------------------- 3. groups
def group_chart(split: str, title: str):
    """Effect 30 to 120 min after the onset per group of storms: Divvy (left) and ride-hail (right), own scales."""
    G = read("groups").query("split == @split")
    groups = list(dict.fromkeys(G.group))
    if split == "rain in first hour":
        groups = sorted(groups, key=lambda g: ["light", "medium", "heavy"].index(g.split()[0]))
    fig, axs = plt.subplots(1, 2, figsize=(10, 0.55 * len(groups) + 1.4), sharey=True, layout="constrained")
    y = np.arange(len(groups))[::-1]
    for ax, m in zip(axs, ["divvy", "rh"]):
        g = G[G["mode"] == m].set_index("group").reindex(groups)
        ax.errorbar(g.pct, y, xerr=[g.pct - g.lo, g.hi - g.pct], fmt="o", ms=8, color=COLORS[m], ecolor=COLORS[m],
                    elinewidth=2, capsize=0, mec="white", mew=1.5)
        for yi, (gr, r) in zip(y, g.iterrows()):
            ax.annotate(f"{r.pct:+.0f}%  (n={int(r.onsets)})", (r.pct, yi), xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=8, color=plots.PAL["ink2"])
        _zero(ax, "x")
        ax.grid(axis="y", visible=False)
        ax.set(title=NAMES[m], xlabel="% vs a dry day, 30-120 min after the onset")
        ax.set_ylim(-0.6, len(groups) - 0.3)
    axs[0].set_yticks(y, groups)
    fig.suptitle(plots.headline(title), x=0.01, ha="left", fontweight="bold", fontsize=11)
    return fig


# --------------------------------------------------------------------------------------------------- 4. ride profile
LABELS = {"fare_trip": "fare per trip", "fare_mile": "fare per mile", "miles_trip": "distance per trip",
          "mins_trip": "duration per trip", "mph": "speed", "shared": "share of pooled trips"}


def profile_chart():
    """How a ride-hail trip changes 30 to 120 min after the onset, against a dry day, with 95% CIs."""
    R = read("ridehail_ratios").query("window == @rq1_rain.MAIN[0]").set_index("mode").reindex(list(LABELS))
    fig, ax = plt.subplots(figsize=(7, 3.2), layout="constrained")
    y = np.arange(len(R))[::-1]
    ax.errorbar(R.pct, y, xerr=[R.pct - R.lo, R.hi - R.pct], fmt="o", ms=8, color=plots.RIDEHAIL,
                ecolor=plots.RIDEHAIL, elinewidth=2, mec="white", mew=1.5)
    for yi, (k, r) in zip(y, R.iterrows()):
        ax.annotate(f"{r.pct:+.1f}%", (r.hi, yi), xytext=(6, 0), textcoords="offset points", va="center",
                    color=plots.PAL["ink"])
    ax.set_yticks(y, [LABELS[k] for k in R.index])
    _zero(ax, "x")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(R.lo.min() - 3, R.hi.max() + 6)
    ax.set(xlabel="% vs a dry day, 30-120 min after the onset", title=plots.headline("Rain makes ride-hail trips shorter, slower and dearer per mile"))
    return fig


def profile_curves(keys=("fare_mile", "miles_trip", "mph")):
    """Some ride-hail trip measures by minutes from the onset, with 95% CI bands."""
    C = read("ridehail_ratio_curves")
    fig, axs = plt.subplots(1, len(keys), figsize=(4 * len(keys), 3.2), sharey=True, layout="constrained")
    for ax, k in zip(axs, keys):
        c = C[C["mode"] == k].sort_values("min")
        ax.plot(c["min"], c.pct, color=plots.RIDEHAIL, lw=2, marker="o", ms=3)
        ax.fill_between(c["min"], c.lo, c.hi, color=plots.RIDEHAIL, alpha=0.18, lw=0)
        ax.axvline(0, color=plots.PAL["ink"], lw=0.8, ls=":")
        _zero(ax)
        ax.set(title=LABELS[k], xlabel="minutes from the first rain", xlim=(-150, 300))
    axs[0].set_ylabel("% vs a dry day")
    return fig


def profile_table() -> pd.DataFrame:
    """Ride-hail trip measures per window, as text with 95% CIs."""
    R = read("ridehail_ratios")
    R = R.assign(effect=R.apply(fmt, axis=1), measure=R["mode"].map(LABELS))
    order = [w[0] for w in rq1_rain.WINDOWS if w[0] not in ("-120 to -30",)] + [rq1_rain.MAIN[0]]
    return R.pivot(index="measure", columns="window", values="effect").reindex(columns=order) \
        .reindex([LABELS[k] for k in LABELS])


# --------------------------------------------------------------------------------------------------- 5. rain ends
def end_curves():
    """Divvy and ride-hail around the end of the rain, against a dry day (no storm's own level: it is raining before)."""
    C = read("end_curves")
    n = int(read("end_windows").onsets.max())
    ax = rq1_rain.plot_curves(C, title=plots.headline(f"When the rain stops ({n} rain ends with at least 4 dry hours after)"))
    ax.set_xlabel("minutes from the end of the rain (15-min bin centres)")
    ax.set_xlim(-120, 240)
    ax.legend(loc="lower right")
    return ax.figure


def end_table() -> pd.DataFrame:
    """Effect per window around the end of the rain, against a dry day."""
    W = read("end_windows")
    W = W.assign(effect=W.apply(fmt, axis=1), mode=W["mode"].map(NAMES))
    return W.pivot(index="window", columns="mode", values="effect") \
        .reindex([w[0] for w in rq1_rain.END_WINDOWS]).rename_axis("minutes from the end of the rain")


# --------------------------------------------------------------------------------------------------- 6. distance, tips
BAND_LABELS = {"d0_1": "under 1 mile", "d1_2": "1-2 miles", "d2_5": "2-5 miles", "d5": "over 5 miles"}
TIP_LABELS = {"tip_trip": "tip per trip", "tipped": "share of trips with a tip", "tip_fare": "tip per dollar of fare",
              "fare_d0_1": "fare, trips under 1 mile", "fare_d1_2": "fare, trips of 1-2 miles",
              "fare_d2_5": "fare, trips of 2-5 miles", "fare_d5": "fare, trips over 5 miles"}


def _dots(ax, T, labels, color, xlabel):
    y = np.arange(len(T))[::-1]
    ax.errorbar(T.pct, y, xerr=[T.pct - T.lo, T.hi - T.pct], fmt="o", ms=8, color=color, ecolor=color, elinewidth=2,
                mec="white", mew=1.5)
    for yi, (k, r) in zip(y, T.iterrows()):
        ax.annotate(f"{r.pct:+.1f}%", (r.hi, yi), xytext=(6, 0), textcoords="offset points", va="center",
                    color=plots.PAL["ink"])
    ax.set_yticks(y, [labels[k] for k in T.index])
    _zero(ax, "x")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(min(T.lo.min(), 0) - 3, T.hi.max() + 7)
    ax.set_xlabel(xlabel)


def distance_chart():
    """Left: % change in ride-hail trips per distance band, 30-120 min after the onset. Right: each band's share of
    the trips gained in the first 4 h, next to its share of the trips expected without rain."""
    W = read("dist_windows").query("window == @rq1_rain.MAIN[0]").set_index("mode").reindex(list(BAND_LABELS))
    T = read("dist_trips").set_index("band").reindex(list(BAND_LABELS))
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.2), layout="constrained")
    _dots(axs[0], W, BAND_LABELS, plots.RIDEHAIL, "% vs a dry day, 30-120 min after the onset")
    axs[0].set_title("Ride-hail trips by distance")
    y = np.arange(len(T))[::-1]
    axs[1].barh(y + 0.2, 100 * T.expected_share, height=0.38, color=plots.PAL["ink3"], label="share of trips, no rain")
    axs[1].barh(y - 0.2, 100 * T.share, height=0.38, color=plots.RIDEHAIL, label="share of the extra trips")
    axs[1].errorbar(100 * T.share, y - 0.2, xerr=[100 * (T.share - T.share_lo), 100 * (T.share_hi - T.share)],
                    fmt="none", ecolor=plots.PAL["ink"], capsize=3, lw=1)
    axs[1].set_yticks(y, [BAND_LABELS[k] for k in T.index])
    axs[1].grid(axis="y", visible=False)
    axs[1].set_axisbelow(True)
    axs[1].set(xlabel="% of trips", title="Who the rain adds: share of the extra trips")
    axs[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    return fig


def distance_table() -> pd.DataFrame:
    """Per distance band: % change, trips gained per storm and shares."""
    W = read("dist_windows").query("window == @rq1_rain.MAIN[0]").set_index("mode")
    T = read("dist_trips").set_index("band")
    out = pd.DataFrame({
        "% vs dry day (30-120 min)": W.apply(fmt, axis=1),
        "trips gained per storm (0-4 h)": T.apply(lambda r: f"{r.trips:+,.0f} [{r.lo:+,.0f}, {r.hi:+,.0f}]", axis=1),
        "share of the gain (%)": T.apply(lambda r: f"{100 * r.share:.0f} [{100 * r.share_lo:.0f}, {100 * r.share_hi:.0f}]",
                                         axis=1),
        "share of trips without rain (%)": (100 * T.expected_share).round(0),
    })
    return out.reindex(list(BAND_LABELS)).rename(index=BAND_LABELS)


def tips_chart():
    """Tips and fares within distance bands, 30-120 min after the onset, against a dry day, with 95% CIs."""
    W = read("tips_windows").query("window == @rq1_rain.MAIN[0]").set_index("mode").reindex(list(TIP_LABELS))
    fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
    _dots(ax, W, TIP_LABELS, plots.RIDEHAIL, "% vs a dry day, 30-120 min after the onset")
    ax.set_title(plots.headline("Tips and fares of comparable trips in the rain"))
    return fig
