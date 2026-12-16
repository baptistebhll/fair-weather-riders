"""Rain and ride-hail: the interactive (Plotly) versions of the charts in src/models/rain_ridehail.py, for the story
notebook and its website. They read the same tables (data/processed/rq1_rain/) and show the exact value, its 95%
interval and the number of storms on hover.

The website (website/plots.js) sets the font, hover labels, height and margins and clears the backgrounds, but restyles
only the first panel's axes: every panel gets its grid and axis colours here, in a neutral ink that suits any paper.
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.models import rain_ridehail as rr
from src.utils import plots

INK, SOFT = plots.PAL["ink"], plots.PAL["ink2"]
GRID, LINE = "rgba(28,27,24,0.13)", "rgba(28,27,24,0.55)"
NAMES, COLORS = rr.NAMES, rr.COLORS
PCT = "%{x:+.1f}%"
INTERVAL = "95% interval %{customdata[0]:+.1f}% to %{customdata[1]:+.1f}%"


def rgba(color: str, alpha: float) -> str:
    """A '#rrggbb' colour with transparency."""
    r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"


def look(fig: go.Figure, height: int = 380, **layout) -> go.Figure:
    """The shared look: transparent backgrounds, neutral axes on every panel, no title."""
    fig.update_layout(template="plotly_white", height=height, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=60, r=16, t=40, b=50),
                      font=dict(family="Libre Franklin, Helvetica Neue, Arial, sans-serif", size=12, color=INK),
                      hoverlabel=dict(font_size=12), **layout)
    axes = dict(gridcolor=GRID, linecolor=LINE, zerolinecolor=LINE, showline=True, ticks="outside", tickcolor=LINE,
                tickfont=dict(color=SOFT))
    fig.update_xaxes(tickangle=0, **axes)
    fig.update_yaxes(**axes)
    fig.update_annotations(font=dict(size=13, color=INK))
    return fig


def inside_legend(x: float = 0.01, y: float = 0.02, right: bool = False) -> dict:
    """A legend inside the plot, as the page leaves no room above or below it."""
    return dict(x=x, y=y, xanchor="right" if right else "left", yanchor="bottom", bgcolor="rgba(0,0,0,0)",
                orientation="v")


def bottom_title(fig, text: str):
    """One x-axis title centred under all panels (two titles side by side collide on a phone)."""
    fig.add_annotation(text=text, xref="paper", yref="paper", x=0.5, y=0, yanchor="top", yshift=-32, showarrow=False,
                       font=dict(size=12))


def curve(fig, c, name, color, unit, showlegend=True, row=None, col=None, when="from the first rain"):
    """A % curve by minutes from the event, its 95% band, and a hover with the interval and the count."""
    rc = dict(row=row, col=col) if row else {}
    fig.add_trace(go.Scatter(x=c["min"], y=c.hi, mode="lines", line=dict(width=0), hoverinfo="skip",
                             showlegend=False, legendgroup=name), **rc)
    fig.add_trace(go.Scatter(x=c["min"], y=c.lo, mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor=rgba(color, 0.18), hoverinfo="skip", showlegend=False, legendgroup=name), **rc)
    fig.add_trace(go.Scatter(x=c["min"], y=c.pct, name=name, mode="lines+markers", legendgroup=name,
                             showlegend=showlegend, line=dict(color=color, width=2), marker=dict(size=5, color=color),
                             customdata=np.c_[c.lo, c.hi, c.onsets],
                             hovertemplate=f"{name}, %{{x}} min {when}: %{{y:+.1f}}%<br>{INTERVAL}"
                                           f"<br>%{{customdata[2]:.0f}} {unit}<extra></extra>"), **rc)


def zero_lines(fig, row=None, col=None, vertical_at=0):
    """The no-change line, and a dotted line at the event if vertical_at is not None."""
    rc = dict(row=row, col=col) if row else {}
    fig.add_hline(y=0, line_color=SOFT, line_width=1, **rc)
    if vertical_at is not None:
        fig.add_vline(x=vertical_at, line_color=SOFT, line_width=1, line_dash="dot", **rc)


def dots(fig, T, labels, color, row=None, col=None, unit="storms", what="", texts=True):
    """Dot-and-whisker rows (pct, lo, hi, onsets indexed like labels), first row on top, values beside the dots."""
    rc = dict(row=row, col=col) if row else {}
    y = [labels[k] for k in T.index]
    fig.add_trace(go.Scatter(
        x=T.pct, y=y, mode="markers+text" if texts else "markers", showlegend=False,
        marker=dict(size=11, color=color, line=dict(color="white", width=1.5)),
        error_x=dict(type="data", symmetric=False, array=T.hi - T.pct, arrayminus=T.pct - T.lo, color=color,
                     thickness=2.2, width=0),
        text=T.pct.map("{:+.1f}%".format), textposition="top center", textfont=dict(size=11, color=SOFT),
        customdata=np.c_[T.lo, T.hi, T.onsets],
        hovertemplate=f"%{{y}}{what}: {PCT}<br>{INTERVAL}<br>%{{customdata[2]:.0f}} {unit}<extra></extra>"), **rc)
    fig.add_vline(x=0, line_color=SOFT, line_width=1, **rc)
    fig.update_yaxes(categoryorder="array", categoryarray=y[::-1], showgrid=False, **rc)


# --------------------------------------------------------------------------------------------------- 1. curves
def onset_curves() -> go.Figure:
    """Divvy and ride-hail around real rain onsets (left) and around fake onsets on dry days (right)."""
    n = int(rr.read("windows").onsets.max())
    k = int(rr.read("placebo_windows").onsets.max())
    fig = make_subplots(1, 2, shared_yaxes=True, horizontal_spacing=0.05,
                        subplot_titles=(f"{n} rain onsets", f"Placebo: {k} dry days"))
    for col, table, unit in [(1, "curves", "storms"), (2, "placebo_curves", "dry days")]:
        C = rr.read(table)
        for m in ["divvy", "rh"]:
            curve(fig, C[C["mode"] == m].sort_values("min"), NAMES[m], COLORS[m], unit, col == 1, 1, col)
        zero_lines(fig, 1, col)
    fig.update_xaxes(range=[-160, 310], tick0=0, dtick=120)
    fig.update_yaxes(title_text="% vs a dry day", row=1, col=1)
    bottom_title(fig, "minutes from the first rain")
    return look(fig, legend=inside_legend())


# --------------------------------------------------------------------------------------------------- 2. trips
def trips_chart() -> go.Figure:
    """Trips lost by Divvy and gained by ride-hail per storm, first four hours, with 95% intervals."""
    T = rr.read("trips_moved").set_index("mode").loc[["divvy", "rh"]]
    fig = go.Figure()
    for m, r in T.iterrows():
        fig.add_trace(go.Bar(
            y=[NAMES[m]], x=[r.trips], orientation="h", width=0.5, marker_color=COLORS[m], showlegend=False,
            error_x=dict(type="data", symmetric=False, array=[r.hi - r.trips], arrayminus=[r.trips - r.lo], color=INK,
                         thickness=1.2, width=6),
            customdata=[[r.lo, r.hi, r.expected, 100 * r.trips / r.expected, r.onsets]],
            hovertemplate=f"{NAMES[m]}: %{{x:+,.0f}} trips per storm in the first 4 hours"
                          "<br>95% interval %{customdata[0]:+,.0f} to %{customdata[1]:+,.0f}"
                          "<br>%{customdata[2]:,.0f} trips expected without rain (%{customdata[3]:+.1f}%)"
                          "<br>%{customdata[4]:.0f} storms<extra></extra>"))
        fig.add_annotation(x=r.trips / 2, y=NAMES[m], text=f"{r.trips:+,.0f} trips", showarrow=False,  # above the bar
                           yshift=26, font=dict(size=12))
    fig.add_vline(x=0, line_color=SOFT, line_width=1)
    fig.update_yaxes(categoryorder="array", categoryarray=[NAMES["rh"], NAMES["divvy"]], showgrid=False)
    fig.update_xaxes(title_text="trips per storm vs no rain, first 4 hours",
                     tickformat=",", range=[T.lo.min() * 1.15, T.hi.max() * 1.1])
    return look(fig, height=260)


# --------------------------------------------------------------------------------------------------- 3. groups
def group_chart(split: str) -> go.Figure:
    """Effect 30 to 120 min after the onset per group of storms: Divvy (left) and ride-hail (right), own scales."""
    G = rr.read("groups").query("split == @split")
    groups = list(dict.fromkeys(G.group))
    if split == "rain in first hour":
        groups = sorted(groups, key=lambda g: ["light", "medium", "heavy"].index(g.split()[0]))
    fig = make_subplots(1, 2, shared_yaxes=True, horizontal_spacing=0.06, subplot_titles=(NAMES["divvy"], NAMES["rh"]))
    for col, m in enumerate(["divvy", "rh"], 1):
        T = G[G["mode"] == m].set_index("group").reindex(groups)
        dots(fig, T, {g: g for g in groups}, COLORS[m], 1, col, what=f", {NAMES[m]}")
        fig.update_xaxes(title_text="% vs a dry day", nticks=5, row=1, col=col)
    return look(fig, height=120 + 70 * len(groups))


# --------------------------------------------------------------------------------------------------- 4. ride profile
def profile_chart() -> go.Figure:
    """How a ride-hail trip changes 30 to 120 min after the onset, against a dry day, with 95% intervals."""
    R = rr.read("ridehail_ratios").query("window == @rr.rq1_rain.MAIN[0]").set_index("mode").reindex(list(rr.LABELS))
    fig = go.Figure()
    dots(fig, R, rr.LABELS, plots.RIDEHAIL)
    fig.update_xaxes(title_text="% vs a dry day (30-120 min)")
    return look(fig, height=360)


def profile_curves(keys=("fare_mile", "miles_trip", "mph")) -> go.Figure:
    """Some ride-hail trip measures by minutes from the onset, with 95% bands."""
    C = rr.read("ridehail_ratio_curves")
    fig = make_subplots(1, len(keys), shared_yaxes=True, horizontal_spacing=0.04,
                        subplot_titles=[rr.LABELS[k] for k in keys])
    for col, k in enumerate(keys, 1):
        curve(fig, C[C["mode"] == k].sort_values("min"), rr.LABELS[k], plots.RIDEHAIL, "storms", False, 1, col)
        zero_lines(fig, 1, col)
    fig.update_xaxes(range=[-160, 310], tickvals=[0, 240])
    fig.update_yaxes(title_text="% vs a dry day", row=1, col=1)
    bottom_title(fig, "minutes from the first rain")
    return look(fig)


# --------------------------------------------------------------------------------------------------- 5. distance, tips
def distance_chart() -> go.Figure:
    """Left: % change in ride-hail trips per distance band, 30-120 min after the onset. Right: each band's share of
    the trips gained in the first 4 h, next to its share of the trips expected without rain."""
    W = rr.read("dist_windows").query("window == @rr.rq1_rain.MAIN[0]").set_index("mode").reindex(list(rr.BAND_LABELS))
    T = rr.read("dist_trips").set_index("band").reindex(list(rr.BAND_LABELS))
    grey = plots.PAL["ink3"]
    key = (f"<span style='color:{grey}'>■</span> dry day  "
           f"<span style='color:{plots.RIDEHAIL}'>■</span> added")
    fig = make_subplots(1, 2, shared_yaxes=True, horizontal_spacing=0.06,
                        subplot_titles=("Change in trips", key))
    dots(fig, W, rr.BAND_LABELS, plots.RIDEHAIL, 1, 1)
    y = [rr.BAND_LABELS[k] for k in T.index]
    # in a horizontal group the first trace is drawn lowest: the rain's share first puts "without rain" on top
    fig.add_trace(go.Bar(
        y=y, x=100 * T.share, orientation="h", name="added by the rain", marker_color=plots.RIDEHAIL, showlegend=False,
        error_x=dict(type="data", symmetric=False, array=100 * (T.share_hi - T.share),
                     arrayminus=100 * (T.share - T.share_lo), color=INK, thickness=1.2, width=4),
        customdata=np.c_[100 * T.share_lo, 100 * T.share_hi, T.trips, T.lo, T.hi, T.onsets],
        hovertemplate="%{y}: %{x:.0f}% of the trips added by the rain (first 4 hours)"
                      "<br>95% interval %{customdata[0]:.0f}% to %{customdata[1]:.0f}%"
                      "<br>%{customdata[2]:+,.0f} trips per storm (%{customdata[3]:+,.0f} to %{customdata[4]:+,.0f})"
                      "<br>%{customdata[5]:.0f} storms<extra></extra>"), 1, 2)
    fig.add_trace(go.Bar(y=y, x=100 * T.expected_share, orientation="h", name="without rain", marker_color=grey,
                         showlegend=False,
                         hovertemplate="%{y}: %{x:.0f}% of ride-hail trips without rain<extra></extra>"), 1, 2)
    fig.update_xaxes(title_text="% vs a dry day", nticks=5, row=1, col=1)
    fig.update_xaxes(title_text="share of trips (%)", nticks=5, row=1, col=2)
    fig.update_layout(barmode="group", bargap=0.3)
    return look(fig)


def tips_chart() -> go.Figure:
    """Tips, and fares within distance bands, 30-120 min after the onset, against a dry day, with 95% intervals."""
    W = rr.read("tips_windows").query("window == @rr.rq1_rain.MAIN[0]").set_index("mode").reindex(list(rr.TIP_LABELS))
    fig = go.Figure()
    dots(fig, W, rr.TIP_LABELS, plots.RIDEHAIL)
    fig.update_xaxes(title_text="% vs a dry day (30-120 min)")
    return look(fig, height=400)


# --------------------------------------------------------------------------------------------------- 6. rain ends
def end_curves() -> go.Figure:
    """Divvy and ride-hail around the end of the rain, against a dry day."""
    C = rr.read("end_curves")
    fig = go.Figure()
    for m in ["divvy", "rh"]:
        curve(fig, C[C["mode"] == m].sort_values("min"), NAMES[m], COLORS[m], "rain ends",
              when="from the end of the rain")
    zero_lines(fig)
    fig.update_xaxes(title_text="minutes from the end of the rain", range=[-125, 245], dtick=60)
    fig.update_yaxes(title_text="% vs a dry day")
    return look(fig, legend=inside_legend(0.99, 0.02, right=True))
