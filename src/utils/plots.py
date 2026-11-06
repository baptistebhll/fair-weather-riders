"""One plotting style for every figure, and the figures of the data sections of the notebook (sizes, distributions,
missing values, correlations)."""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PAL = dict(blue="#2a78d6", orange="#eb6834", aqua="#1baf7a", yellow="#eda100", magenta="#e87ba4",
           green="#008300", violet="#4a3aa7", red="#e34948", gray="#8a8f98",
           ink="#15181d", ink2="#4a4f57", ink3="#8a8f98", rule="#d9dbd8", bg="#fbfbfa")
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
    """Trips per month by rider type, with the e-bike share on a second axis."""
    style()
    m = daily.set_index("date")[["member", "casual", "electric", "trips"]].resample("MS").sum()
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.stackplot(m.index, m.member / 1e3, m.casual / 1e3, colors=[MEMBER, CASUAL], labels=["member", "casual"], alpha=.9)
    ax.set_ylabel("trips per month (thousands)")
    ax.axvline(pd.Timestamp("2020-01-01"), color=PAL["ink2"], lw=.8, ls="--")
    ax.text(pd.Timestamp("2020-02-01"), ax.get_ylim()[1] * .92, "new schema: bike type, no gender",
            fontsize=8, color=PAL["ink2"])
    ax.text(pd.Timestamp("2013-08-01"), ax.get_ylim()[1] * .92, "gender, birth year, bike id", fontsize=8,
            color=PAL["ink2"])
    ax2 = ax.twinx()
    share = (m.electric / m.trips).where(m.index >= "2020-07-01")
    ax2.plot(m.index, 100 * share, color=EBIKE, lw=1.6, label="e-bike share (right)")
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("e-bike share (%)", color=EBIKE)
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", bbox_to_anchor=(0, .86))
    ax.set_title("Divvy trips per month, June 2013 - August 2026")
    return fig


def duration_distribution(hist: pd.DataFrame):
    """Share of trips by whole minute of ride time, by era (after the 60 s - 24 h filter)."""
    style()
    fig, ax = plt.subplots(figsize=(7, 3))
    for era, col in [("pre2020", CLASSIC), ("post2020", EBIKE)]:
        ax.plot(hist.index, 100 * hist[era], color=col, label=era.replace("2020", " 2020"))
    for x in (30, 45):
        ax.axvline(x, color=PAL["ink3"], lw=.7, ls=":")
    ax.set_xlabel("ride time (minutes)")
    ax.set_ylabel("share of trips (%)")
    ax.legend()
    ax.set_title("Ride time by era")
    return fig


def rideable_shares(shares: pd.DataFrame):
    """Monthly share of trips by bike-type label (stacked)."""
    style()
    cols = [c for c in ["docked_bike", "classic_bike", "electric_bike", "electric_scooter"] if c in shares]
    colors = {"docked_bike": PAL["ink3"], "classic_bike": CLASSIC, "electric_bike": EBIKE, "electric_scooter": PAL["magenta"]}
    fig, ax = plt.subplots(figsize=(8, 2.8))
    ax.stackplot(shares.index, *[100 * shares[c] for c in cols], labels=cols, colors=[colors[c] for c in cols])
    ax.set_ylabel("share of trips (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="center left", bbox_to_anchor=(1, .5))
    ax.set_title("Share of trips by bike type label, 2020-2026")
    return fig


def weather_distributions(w: pd.DataFrame):
    """Hourly temperature, precipitation and wind at the Loop grid point (ERA5), plus wind direction."""
    style()
    fig = plt.figure(figsize=(12, 3))
    ax1 = fig.add_subplot(1, 4, 1)
    ax1.hist(w.temperature_2m, bins=np.arange(-30, 38, 1), color=PAL["orange"])
    ax1.set_xlabel("temperature (°C)")
    ax1.set_title("Temperature")
    ax2 = fig.add_subplot(1, 4, 2)
    p = w.precipitation
    ax2.hist(p[p >= 0.1], bins=np.logspace(-1, 1.7, 40), color=PAL["blue"])
    ax2.set_xscale("log")
    ax2.set_xlabel("mm per hour (wet hours only)")
    ax2.set_title(f"Rain ({100 * (p >= 0.1).mean():.0f}% of hours wet)")
    ax3 = fig.add_subplot(1, 4, 3)
    ax3.hist(w.wind_speed_10m, bins=np.arange(0, 16, .5), color=PAL["aqua"])
    ax3.set_xlabel("wind speed at 10 m (m/s)")
    ax3.set_title("Wind speed")
    ax4 = fig.add_subplot(1, 4, 4, projection="polar")
    b = np.radians(np.arange(0, 360, 22.5))
    h, _ = np.histogram(np.radians(w.wind_direction_10m % 360), bins=np.append(b, 2 * np.pi))
    ax4.bar(b, h / h.sum(), width=np.radians(22.5), color=PAL["violet"], alpha=.8)
    ax4.set_theta_zero_location("N")
    ax4.set_theta_direction(-1)
    ax4.set_yticklabels([])
    ax4.set_title("Wind from", pad=12)
    fig.tight_layout()
    return fig


def trips_vs_weather(panel: pd.DataFrame):
    """Daily trips against daytime temperature, coloured by rain; and against wind, net of the month."""
    style()
    d = panel[(panel.trips >= 50) & panel.temp.notna()]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
    wet = d.wet_hours >= 3
    ax[0].scatter(d.temp[~wet], d.trips[~wet] / 1e3, s=3, color=PAL["ink3"], alpha=.4, label="< 3 wet hours")
    ax[0].scatter(d.temp[wet], d.trips[wet] / 1e3, s=3, color=PAL["blue"], alpha=.6, label="≥ 3 wet daytime hours")
    ax[0].set_xlabel("daytime mean temperature (°C)")
    ax[0].set_ylabel("trips that day (thousands)")
    ax[0].legend(markerscale=4)
    ax[0].set_title("Daily trips vs temperature")
    r = d.log_trips - d.groupby(["year", "month", "weekend"]).log_trips.transform("mean")
    bins = pd.cut(d.wind, np.arange(0, 11, 1))
    g = r.groupby(bins, observed=True).agg(["mean", "sem", "size"])
    g = g[g["size"] >= 20]
    x = [i.mid for i in g.index]
    ax[1].errorbar(x, 100 * g["mean"], yerr=196 * g["sem"], fmt="o-", color=PAL["aqua"], ms=4)
    ax[1].axhline(0, color=PAL["ink3"], lw=.7)
    ax[1].set_xlabel("daytime mean wind (m/s)")
    ax[1].set_ylabel("trips vs same month & day type (%)")
    ax[1].set_title("Daily trips vs wind, within month and day type")
    fig.tight_layout()
    return fig


def correlation_heatmaps(raw: pd.DataFrame, within: pd.DataFrame):
    """Raw and within-month daily correlations between trips and weather, side by side."""
    style()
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


def wind_series_by_year(t: pd.DataFrame):
    """Mean wind per year in ERA5 and in Open-Meteo's default series."""
    style()
    fig, ax = plt.subplots(figsize=(6, 2.6))
    ax.plot(t.index, t.era5_mean_ms, "o-", color=PAL["aqua"], label="ERA5 (used)")
    ax.plot(t.index, t.default_mean_ms, "o-", color=PAL["ink3"], label="Open-Meteo default blend")
    ax.set_ylabel("mean 10 m wind (m/s)")
    ax.legend()
    ax.set_title("Mean wind speed per year, two Open-Meteo series")
    return fig
