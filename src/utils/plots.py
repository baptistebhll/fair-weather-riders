"""One plotting style for every figure, and the figures of the data sections of the notebook."""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

PAL = dict(blue="#2a78d6", orange="#eb6834", aqua="#1baf7a", yellow="#eda100", magenta="#e87ba4", violet="#4a3aa7",
           ink="#15181d", ink2="#4a4f57", ink3="#8a8f98", rule="#d9dbd8")
CLASSIC, EBIKE = PAL["blue"], PAL["orange"]
DIVVY, RIDEHAIL = PAL["aqua"], PAL["violet"]
MEMBER, CASUAL = PAL["blue"], PAL["yellow"]


def style():
    """Apply the shared matplotlib style."""
    mpl.rcParams.update({
        "figure.dpi": 80, "savefig.dpi": 160, "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": PAL["ink3"],
        "axes.labelcolor": PAL["ink2"], "xtick.color": PAL["ink2"], "ytick.color": PAL["ink2"],
        "axes.grid": True, "grid.color": PAL["rule"], "grid.linewidth": 0.6,
        "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlelocation": "left",
        "legend.frameon": False, "figure.facecolor": "white",
    })


def monthly_trips(daily: pd.DataFrame):
    """Trips per month by rider type."""
    m = daily.set_index("date")[["member", "casual"]].resample("MS").sum()
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.stackplot(m.index, m.member / 1e3, m.casual / 1e3, colors=[MEMBER, CASUAL], labels=["member", "casual"], alpha=.9)
    ax.set_ylabel("trips per month (thousands)")
    ax.legend(loc="upper left")
    ax.set_title("Divvy trips per month, January 2021 - May 2025")
    return fig


def duration_distribution(hist: pd.Series):
    """Share of trips by whole minute of ride time."""
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(hist.index, 100 * hist, color=CLASSIC)
    ax.set_xlabel("ride time (minutes)")
    ax.set_ylabel("share of trips (%)")
    ax.set_title("Ride time")
    return fig


def rideable_shares(shares: pd.DataFrame):
    """Monthly share of trips by bike-type label (stacked)."""
    colors = {"docked_bike": PAL["ink3"], "classic_bike": CLASSIC, "electric_bike": EBIKE, "electric_scooter": PAL["magenta"]}
    cols = [c for c in colors if c in shares]
    fig, ax = plt.subplots(figsize=(8, 2.8))
    ax.stackplot(shares.index, *[100 * shares[c] for c in cols], labels=cols, colors=[colors[c] for c in cols])
    ax.set_ylabel("share of trips (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="center left", bbox_to_anchor=(1, .5))
    ax.set_title("Share of trips by bike type label")
    return fig


def trips_vs_weather(panel: pd.DataFrame):
    """Daily trips against daytime temperature, coloured by rain."""
    fig, ax = plt.subplots(figsize=(6, 3.4))
    wet = panel.wet_hours >= 3
    ax.scatter(panel.temp[~wet], panel.trips[~wet] / 1e3, s=3, color=PAL["ink3"], alpha=.4, label="< 3 wet hours")
    ax.scatter(panel.temp[wet], panel.trips[wet] / 1e3, s=3, color=PAL["blue"], alpha=.6, label="≥ 3 wet daytime hours")
    ax.set_xlabel("daytime mean temperature (°C)")
    ax.set_ylabel("trips that day (thousands)")
    ax.legend(markerscale=4)
    ax.set_title("Daily trips vs temperature")
    return fig


def correlation_heatmaps(raw: pd.DataFrame, within: pd.DataFrame):
    """Raw and within-month daily correlations between trips and weather, side by side."""
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, m, t in [(axs[0], raw, "raw daily correlations"), (axs[1], within, "within year-month and day type")]:
        im = ax.imshow(m.values, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(m)), m.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(m)), m.index)
        ax.grid(False)
        for i in range(len(m)):
            for j in range(len(m)):
                ax.text(j, i, f"{m.values[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(m.values[i, j]) > .5 else PAL["ink"])
        ax.set_title(t)
    fig.colorbar(im, ax=axs, shrink=.8)
    return fig
