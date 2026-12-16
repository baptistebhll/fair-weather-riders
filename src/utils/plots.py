"""One plotting style for every figure, and the figures of the data sections of the notebook."""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

# Muted print colours, to sit on the story's newsprint as well as on white.
PAL = dict(blue="#2c5d8f", orange="#c95a28", aqua="#2a7d66", yellow="#c9951c", magenta="#a8466f", violet="#5a3d8c",
           ink="#1c1b18", ink2="#4b4840", ink3="#8b8579", rule="#ddd6c7")
CLASSIC, EBIKE = PAL["blue"], PAL["orange"]
DIVVY, RIDEHAIL = PAL["aqua"], PAL["violet"]
MEMBER, CASUAL = PAL["blue"], PAL["yellow"]
HEADLINES = True  # chart titles that state the finding; the story notebook turns them off, its text says it
PAGE = False  # the story: every chart shows its type at the same size once the page fits it to its width
PAGE_WIDTH, TEXT, SMALL, TITLE = 756, 13, 12, 14  # that width and the type sizes, in the page's pixels


def headline(text: str) -> str:
    """A chart's headline title, or nothing when HEADLINES is off (panel labels are kept either way)."""
    return text if HEADLINES else ""


FONT = ["Libre Franklin", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]  # the story's sans, if installed


def style():
    """Apply the shared matplotlib style, and draw notebook figures as SVG (sharp at any size)."""
    mpl.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 160, "font.size": 10, "font.family": "sans-serif", "font.sans-serif": FONT,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": PAL["ink2"], "axes.linewidth": .8,
        "axes.labelcolor": PAL["ink2"], "xtick.color": PAL["ink2"], "ytick.color": PAL["ink2"], "text.color": PAL["ink"],
        "axes.grid": True, "grid.color": PAL["rule"], "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlelocation": "left", "axes.titlecolor": PAL["ink"],
        "legend.frameon": False, "figure.facecolor": "white", "svg.fonttype": "none",  # text stays text, set by the page
    })
    try:
        from matplotlib_inline.backend_inline import set_matplotlib_formats
        set_matplotlib_formats("svg")
    except ImportError:
        return
    if PAGE:  # size each figure's type for the page just before the notebook draws it
        svg = get_ipython().display_formatter.formatters["image/svg+xml"]
        draw = svg.lookup_by_type(mpl.figure.Figure)
        svg.for_type(mpl.figure.Figure, lambda fig: draw(for_page(fig)))


def for_page(fig):
    """Set the figure's type so that, drawn PAGE_WIDTH pixels wide, all of it shows at the page's sizes:
    titles at TITLE in bold, smaller notes at SMALL, the rest (ticks, labels, legends) at TEXT."""
    titles = {t for ax in fig.axes for t in (ax.title, ax._left_title, ax._right_title)} | {fig._suptitle}
    base = mpl.rcParams["font.size"]
    texts = [t for t in fig.findobj(mpl.text.Text) if t.get_text().strip() and t.get_visible()]
    size = {t: TITLE if t in titles else SMALL if t.get_fontsize() < .88 * base else TEXT for t in texts}
    for t in fig.findobj(mpl.legend.Legend):
        size.update((x, TEXT) for x in t.get_texts())
    for _ in range(2):  # the page fits the drawing's tight box, which moves a little with the type
        pt = fig.get_tightbbox().width * 72 / PAGE_WIDTH  # points in one page pixel
        for t, px in size.items():
            t.set_fontsize(px * pt)
            if px == TITLE:
                t.set_fontweight("bold")
    return fig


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
