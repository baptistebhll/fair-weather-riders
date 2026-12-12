"""Wind and Divvy: how windy Chicago is, how many departures a windy hour costs, who keeps riding, and how much a
headwind slows a ride. Used by wind_analysis.ipynb.

Wind is the ERA5 10 m wind at the Loop grid point, in m/s."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from src.data.panels.trip_tables import SLIM
from src.data.weather.weather_loop import load
from src.models import rq2_wind
from src.models.rain_ebikes import hourly_departures, weather_panel
from src.utils import paths, plots

SEASONS = ["Winter", "Spring", "Summer", "Autumn"]
SEASON_COLORS = [plots.PAL["blue"], plots.PAL["aqua"], plots.PAL["yellow"], plots.PAL["orange"]]
EDGES = [0, 3, 5, 7, np.inf]                       # wind bands in m/s; the first one is the calm reference
BANDS = ["calm (< 3)", "3-5", "5-7", "7+"]
SECTORS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


# Shared look of the interactive charts
def styled(fig, title, height=380):
    fig.update_layout(template="plotly_white", height=height, title=dict(text=f"<b>{title}</b>", x=.01, y=.97),
                      font=dict(family="Helvetica, Arial, sans-serif", size=12, color=plots.PAL["ink2"]),
                      margin=dict(l=60, r=20, t=90, b=50), hoverlabel=dict(font_size=12),
                      legend=dict(orientation="h", x=0, y=1.0, yanchor="bottom"))
    return fig


def season(month):
    return pd.Series(np.asarray(month) % 12 // 3).map(dict(enumerate(SEASONS))).to_numpy()


# -------- 1: How windy is Chicago? --------


# Hourly weather inside the trip window, with season and the direction sector the wind blows from
def weather():
    w = load()
    w = w[w.time_local.between(paths.WINDOW[0], paths.WINDOW[1], inclusive="left")].copy()
    w["season"] = season(w.time_local.dt.month)
    w["clock"] = w.time_local.dt.hour
    w["sector"] = np.array(SECTORS)[((w.wind_direction_10m + 22.5) % 360 // 45).astype(int)]
    return w


# Typical wind and share of strong-wind hours by season, during riding hours (06-23)
def wind_by_season(w):
    day = w[w.clock.between(6, 23)]
    g = day.groupby("season").wind_speed_10m
    table = pd.DataFrame({"median (m/s)": g.median(), "mean (m/s)": g.mean(),
                          "hours ≥ 5 m/s (%)": 100 * g.apply(lambda s: s.ge(5).mean()),
                          "hours ≥ 7 m/s (%)": 100 * g.apply(lambda s: s.ge(7).mean()),
                          "mean gust (m/s)": day.groupby("season").wind_gusts_10m.mean()})
    return table.loc[SEASONS]


# Mean wind by month, and by clock hour for each season
def climate_chart(w):
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
    month = w.groupby(w.time_local.dt.month).wind_speed_10m
    q = month.quantile([.25, .75]).unstack()
    left.fill_between(q.index, q[.25], q[.75], color=plots.PAL["blue"], alpha=.18, label="middle half of hours")
    left.plot(month.mean(), color=plots.PAL["blue"], marker="o", ms=3.5, label="mean")
    left.set(xticks=range(1, 13), xticklabels=list("JFMAMJJASOND"), ylabel="wind speed (m/s)", ylim=(0, None),
             title="Windiest from November to April")
    left.legend(loc="lower left")
    for name, color in zip(SEASONS, SEASON_COLORS):
        right.plot(w[w.season == name].groupby("clock").wind_speed_10m.mean(), color=color, label=name)
    right.set(xticks=range(0, 24, 3), xlabel="hour of day", ylabel="mean wind speed (m/s)", ylim=(0, None),
              title="Windiest in the afternoon")
    right.legend(ncol=2, loc="lower left")
    return fig


# Mean hour-to-hour change in wind speed by UTC hour: ERA5 jumps at 09 and 21 UTC, where its assimilation windows meet
def utc_jumps(w):
    utc = w.time_local.dt.tz_localize("America/Chicago", ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
    jump = w.sort_values("time_local").wind_speed_10m.diff().abs()
    return jump.groupby(utc.dt.hour.rename("UTC hour")).mean().rename("mean change (m/s)")


# Where the wind comes from in each season (share of riding hours per sector, split by speed)
def wind_rose(w):
    day = w[w.clock.between(6, 23)]
    speed = pd.cut(day.wind_speed_10m, EDGES, labels=BANDS, right=False)
    colors = [plots.PAL["rule"], plots.PAL["aqua"], plots.PAL["blue"], plots.PAL["violet"]]
    fig = make_subplots(1, 4, specs=[[{"type": "polar"}] * 4], subplot_titles=SEASONS, horizontal_spacing=.06)
    for i, name in enumerate(SEASONS):
        sub = day.season == name
        share = 100 * pd.crosstab(day.sector[sub], speed[sub], normalize="all").reindex(SECTORS).fillna(0)
        for band, color in zip(BANDS, colors):
            fig.add_trace(go.Barpolar(r=share[band], theta=SECTORS, name=f"{band} m/s", marker_color=color,
                                      legendgroup=band, showlegend=i == 0,
                                      hovertemplate=f"{name}, wind from %{{theta}}, {band} m/s: %{{r:.1f}}% of hours"
                                                    "<extra></extra>"), 1, i + 1)
    fig.update_polars(angularaxis=dict(direction="clockwise", rotation=90, tickfont_size=10),
                      radialaxis=dict(range=[0, 24], tickvals=[10, 20], ticksuffix="%", tickfont_size=9))
    fig.update_annotations(yshift=12, font_size=13)
    styled(fig, "Where the wind blows from, riding hours 06-23", height=400)
    return fig.update_layout(legend=dict(y=-.12, yanchor="top"), margin_b=70)


# -------- 2: Departures in windy hours --------


# Hourly departures (docks with both bike types, shared with the rain chapter) with the weather of that hour, cached
def hourly_panel():
    cache = paths.out(2) / "hourly_departures.parquet"
    if cache.exists():
        counts = pd.read_parquet(cache)
    else:
        counts = hourly_departures()[0]
        counts.to_parquet(cache, index=False)
    panel = weather_panel(counts)
    # ERA5 wind is instantaneous at the full hour: average the start and the end of each hour
    w = load().set_index("time_local").wind_speed_10m
    panel["wind"] = panel.hour.map((w + w.shift(-1, freq="h")) / 2)
    panel["band"] = pd.cut(panel.wind, EDGES, labels=BANDS, right=False)
    return panel.dropna(subset=["wind"])


# Dry hours, each windy one joined to the mean of calm dry hours with the same month, clock hour, day type and
# temperature band
def matched_hours(panel, minimum=3):
    keys = ["rider", "month", "clock", "weekend", "temp_band"]
    dry = panel[panel.rain.eq(0)]
    calm = dry[dry.band == BANDS[0]].groupby(keys)[["classic", "ebike"]]
    reference = calm.mean().add_suffix("_calm").assign(n_calm=calm.size())
    windy = dry[dry.band != BANDS[0]].join(reference, on=keys)
    return windy[windy.n_calm.ge(minimum)]


# Change in departures against matched calm hours for each wind band, with 95% intervals from resampling months
def band_effects(windy, seed=401):
    riders = ["all", "member", "casual"]
    bands = BANDS[1:]
    months = sorted(windy.month.unique())
    # only hours where all three rider rows found a calm match, so groups are compared on the same hours
    windy = windy[windy.groupby("hour").rider.transform("size").eq(3)]
    grid = pd.MultiIndex.from_product([months, bands, riders], names=["month", "band", "rider"])
    cols = ["classic", "ebike", "classic_calm", "ebike_calm"]
    sums = windy.groupby(["month", "band", "rider"], observed=True)[cols].sum().reindex(grid, fill_value=0)
    values = sums.to_numpy().reshape(len(months), len(bands), len(riders), 4)

    def contrasts(t):
        c, e, cc, ec = np.moveaxis(t, -1, 0)                      # each: band x rider
        total = 100 * ((c + e) / (cc + ec) - 1)
        return np.stack([total[:, 0], total[:, 1], total[:, 2],
                         100 * (c[:, 0] / cc[:, 0] - 1), 100 * (e[:, 0] / ec[:, 0] - 1),
                         100 * (e[:, 0] / (c[:, 0] + e[:, 0]) - ec[:, 0] / (cc[:, 0] + ec[:, 0]))])

    names = ["All (%)", "Members (%)", "Casual (%)", "Classic (%)", "Electric (%)", "Electric share (pp)"]
    point = contrasts(values.sum(axis=0))
    draws = np.random.default_rng(seed).integers(len(months), size=(2000, len(months)))
    sampled = np.array([contrasts(values[d].sum(axis=0)) for d in draws])
    lo, hi = np.quantile(sampled, [.025, .975], axis=0)
    hours = windy[windy.rider == "all"].groupby("band", observed=True).size().reindex(bands)
    rows = [dict(measure=n, band=b, estimate=point[i, j], low=lo[i, j], high=hi[i, j], hours=hours[b])
            for i, n in enumerate(names) for j, b in enumerate(bands)]
    return pd.DataFrame(rows)


# Two groups side by side per wind band, with 95% whiskers; hover shows the interval and the number of hours
def band_chart(effects, measures, labels, colors, title, ylabel="change vs matched calm hours (%)"):
    fig = go.Figure()
    for measure, label, color in zip(measures, labels, colors):
        r = effects[effects.measure == measure]
        fig.add_trace(go.Bar(x=r.band, y=r.estimate, name=label, marker_color=color,
                             error_y=dict(type="data", symmetric=False, array=r.high - r.estimate,
                                          arrayminus=r.estimate - r.low, color=plots.PAL["ink"], thickness=1.2),
                             text=r.estimate.map("{:+.1f}%".format), textposition="inside",
                             insidetextanchor="start", textfont_color="white",
                             customdata=np.c_[r.low, r.high, r.hours],
                             hovertemplate=f"{label}, %{{x}} m/s: %{{y:+.1f}}%<br>95% interval %{{customdata[0]:+.1f}} "
                                           "to %{customdata[1]:+.1f}<br>%{customdata[2]} matched hours<extra></extra>"))
    fig.add_hline(y=0, line_color=plots.PAL["ink2"], line_width=1)
    fig.update_layout(barmode="group", uniformtext=dict(minsize=9, mode="hide"),
                      xaxis_title="wind speed during the hour (m/s)", yaxis_title=ylabel)
    return styled(fig, title)


# -------- 3: Where the wind bites --------


# Lake Michigan shoreline, simplified from the City of Chicago community-area boundaries (lat, lng), south to north
SHORE = np.array([
    (41.721, -87.525), (41.739, -87.530), (41.741, -87.524), (41.753, -87.544), (41.759, -87.543), (41.763, -87.558),
    (41.777, -87.570), (41.785, -87.568), (41.785, -87.577), (41.791, -87.579), (41.796, -87.575), (41.841, -87.608),
    (41.866, -87.606), (41.869, -87.616), (41.881, -87.616), (41.887, -87.610), (41.888, -87.602), (41.889, -87.608),
    (41.891, -87.599), (41.897, -87.616), (41.905, -87.624), (41.911, -87.625), (41.914, -87.620), (41.915, -87.625),
    (41.957, -87.642), (41.963, -87.631), (41.968, -87.631), (41.971, -87.645), (41.990, -87.654), (42.007, -87.655),
    (42.021, -87.664), (42.023, -87.672)])
SHORE_BANDS = [0, .5, 1, 3, np.inf]
SHORE_LABELS = ["< 0.5 km", "0.5-1 km", "1-3 km", "3+ km"]


# Distance (km) from each point to the shoreline, on a flat local projection
def shore_km(lat, lng):
    kx, ky = 111.32 * np.cos(np.radians(41.88)), 110.57
    p = np.c_[np.asarray(lng) * kx, np.asarray(lat) * ky][:, None, :]
    a = np.c_[SHORE[:-1, 1] * kx, SHORE[:-1, 0] * ky][None]
    b = np.c_[SHORE[1:, 1] * kx, SHORE[1:, 0] * ky][None]
    t = np.clip(((p - a) * (b - a)).sum(-1) / ((b - a) ** 2).sum(-1), 0, 1)
    return np.linalg.norm(p - (a + t[..., None] * (b - a)), axis=-1).min(axis=1)


# For every docking station and month: departures in windy (5 m/s or more) dry hours, and the departures expected from
# calm dry hours of the same month, clock hour, day type and temperature band. Station-months with fewer than 30
# departures, and each station's first and last month, are left out.
def station_months(panel):
    cache = paths.out(2) / "station_hours.parquet"
    if cache.exists():
        counts = pd.read_parquet(cache)
    else:
        parts = []
        for month in pd.period_range(paths.WINDOW[0], pd.Timestamp(paths.WINDOW[1]) - pd.Timedelta(days=1), freq="M"):
            r = pd.read_parquet(SLIM / f"{month}.parquet", columns=["started_at", "bike", "skey", "s_rack"])
            r = r[r.bike.isin(["classic", "ebike"]) & r.skey.notna() & ~r.s_rack]
            parts.append(r.groupby([r.skey, r.started_at.dt.floor("h").rename("hour")]).size().rename("n").reset_index())
        counts = pd.concat(parts, ignore_index=True)
        counts.to_parquet(cache, index=False)
    keys = ["month", "clock", "weekend", "temp_band"]
    hours = panel[panel.rider.eq("all") & panel.rain.eq(0)].copy()
    hours["kind"] = np.select([hours.wind < 3, hours.wind >= 5], ["calm", "windy"], "other")
    counts = counts.assign(month=counts.hour.dt.to_period("M"))
    active = counts.groupby(["skey", "month"]).n.sum().loc[lambda s: s >= 30].reset_index()
    first, last = (active.groupby("skey").month.transform(f) for f in ("min", "max"))
    active = active.loc[active.month.ne(first) & active.month.ne(last), ["skey", "month"]]
    d = counts.merge(active).drop(columns="month").merge(hours[["hour", "kind"] + keys], on="hour")
    dep = d.groupby(["skey"] + keys + ["kind"]).n.sum().unstack(fill_value=0)
    n_hours = hours.groupby(keys + ["kind"]).size().unstack(fill_value=0).add_suffix("_hours")
    cells = dep.join(n_hours, on=keys).query("calm_hours >= 3 and windy_hours > 0")
    cells["expected"] = cells.calm / cells.calm_hours * cells.windy_hours
    out = cells.groupby(["skey", "month"])[["windy", "expected"]].sum().reset_index()
    st = pd.read_parquet(paths.DIVVY / "stations.parquet").set_index("station_id")
    return out.join(st[["name", "lat", "lng"]], on="skey")


# One row per station with enough windy-hour exposure: change vs calm hours and distance to the shore
def stations(months, minimum=100):
    s = months.groupby(["skey", "name", "lat", "lng"])[["windy", "expected"]].sum().reset_index()
    s = s[s.expected.ge(minimum)].copy()
    s["pct"] = 100 * (s.windy / s.expected - 1)
    s["shore_km"] = shore_km(s.lat, s.lng)
    return s


# Change in departures in windy hours by distance to the shore, 95% intervals from resampling calendar months
def shore_effects(months, s, seed=401):
    m = months[months.skey.isin(s.skey)].merge(s[["skey", "shore_km"]])
    m["band"] = pd.cut(m.shore_km, SHORE_BANDS, labels=SHORE_LABELS, right=False)
    t = m.groupby(["month", "band"], observed=True)[["windy", "expected"]].sum().unstack(fill_value=0)
    windy, expected = t["windy"].to_numpy(), t["expected"].to_numpy()
    draws = np.random.default_rng(seed).integers(len(t), size=(2000, len(t)))
    change = lambda w, e: 100 * (w / e - 1)
    with_gap = lambda c: np.c_[c, c[..., 0] - c[..., -1]]          # shore band minus the inland band, in points
    sampled = with_gap(change(windy[draws].sum(1), expected[draws].sum(1)))
    lo, hi = np.quantile(sampled, [.025, .975], axis=0)
    n = s.groupby(pd.cut(s.shore_km, SHORE_BANDS, labels=SHORE_LABELS, right=False), observed=False).size()
    return pd.DataFrame(dict(estimate=with_gap(change(windy.sum(0), expected.sum(0))[None])[0], low=lo, high=hi,
                             stations=[*n.to_numpy(), np.nan]),
                        index=[*t["windy"].columns, f"{SHORE_LABELS[0]} minus {SHORE_LABELS[-1]} (pp)"])


# Stations coloured by their change in windy hours, sized by their expected departures
def station_map(s):
    s = s.assign(pct_shown=s.pct.clip(-25, 25)).sort_values("expected")
    fig = px.scatter_map(s, lat="lat", lon="lng", color="pct_shown", size="expected", size_max=16, hover_name="name",
                         hover_data={"pct": ":+.1f", "expected": ":.0f", "shore_km": ":.1f", "pct_shown": False,
                                     "lat": False, "lng": False},
                         labels={"pct": "change (%)", "expected": "expected departures", "shore_km": "km to the lake",
                                 "pct_shown": "colour"},
                         color_continuous_scale="RdBu", range_color=[-25, 25], zoom=10.1,
                         center=dict(lat=41.90, lon=-87.67), map_style="carto-positron")
    fig.update_traces(marker_opacity=.85)
    fig.update_layout(coloraxis_colorbar=dict(title="vs calm<br>hours (%)", len=.6))
    return styled(fig, "Departures in windy hours (5 m/s or more), by station", height=760).update_layout(width=720)


# -------- 4: The headwind on the ride --------


# Ride-time change by 1 m/s bin of wind along the trip (the P2 table, rebuilt if missing)
def headwind_table():
    f = paths.RQ[2] / "slowdown_pooled.csv"
    if not f.exists():
        rq2_wind.main()
    return pd.read_csv(f)


# Median ride time and how often riders face a headwind, in one riding season
def exposure(year=2024):
    w = load()[["time_local", "wind_speed_10m", "wind_direction_10m"]].set_axis(["hr", "ws", "wd"], axis=1)
    s = rq2_wind.sample(year)
    rows = []
    for bike, rider in rq2_wind.GROUPS:
        g = s[(s.bike == bike) & (s.rider == rider)]
        head = rq2_wind.with_wind(g, w)["head"]
        rows.append(dict(bike=bike, rider=rider, trips=len(g), median_min=g.dur_s.median() / 60,
                         headwind_3=100 * head.ge(3).mean(), headwind_5=100 * head.ge(5).mean()))
    return pd.DataFrame(rows).set_index(["bike", "rider"])


# Seconds gained or lost on a median ride at 5 m/s of tailwind and headwind
def seconds_at_5(table, exp):
    pct = rq2_wind.summary_table(table)
    out = pct.join(exp.median_min)
    out["tailwind (s)"] = out["5 m/s tailwind"] / 100 * out.median_min * 60
    out["headwind (s)"] = out["5 m/s headwind"] / 100 * out.median_min * 60
    return out.round(1)


# Ride time by wind along the trip, with next week's wind as a placebo
def headwind_chart(table):
    fig = go.Figure()
    lines = [("classic", "member", plots.CLASSIC, "classic, member", "solid"),
             ("classic", "casual", plots.PAL["aqua"], "classic, casual", "solid"),
             ("ebike", "member", plots.EBIKE, "e-bike, member", "solid"),
             ("classic", "member", plots.PAL["ink3"], "placebo: next week's wind", "dash")]
    for bike, rider, color, label, dash in lines:
        spec = "placebo" if dash == "dash" else "main"
        b = table[(table.spec == spec) & (table.bike == bike) & (table.rider == rider) & table.bin.abs().le(8)]
        b = b.sort_values("bin")
        fig.add_trace(go.Scatter(x=b.bin, y=b.pct, name=label, mode="lines+markers" if spec == "main" else "lines",
                                 line=dict(color=color, width=2 if spec == "main" else 1.4, dash=dash),
                                 marker_size=6, customdata=b.n,
                                 hovertemplate=f"{label}<br>%{{x}} m/s: %{{y:+.2f}}% ride time"
                                               "<br>%{customdata:,} trips<extra></extra>"))
    fig.add_hline(y=0, line_color=plots.PAL["ink2"], line_width=1)
    fig.add_vline(x=0, line_color=plots.PAL["ink2"], line_width=1)
    for x, text in [(-4, "← tailwind"), (4, "headwind →")]:
        fig.add_annotation(x=x, y=-2.4, text=text, showarrow=False, font_color=plots.PAL["ink3"])
    fig.update_layout(xaxis=dict(title="wind along the trip (m/s)", dtick=2), yaxis_title="change in ride time (%)")
    return styled(fig, "A headwind costs more than a tailwind gives back", height=420)