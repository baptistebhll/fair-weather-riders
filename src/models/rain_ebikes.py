import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


from src.data.panels.storms import HOL
from src.data.panels.trip_tables import SLIM
from src.data.weather.weather_loop import load
from src.utils import paths, plots

BIKES  = ["classic", "ebike"] 
COLORS = [plots.CLASSIC, plots.EBIKE]


# Rainfall and Divvy departures, using the P2 monthly slim trip partitions


# --------- 1: Departures after rain begins --------


# Plot the P2 Divvy departure curve around rain onset, including its uncertainty band
def divvy_departure_curve(): 
    curve = pd.read_csv(paths.RAIN_RIDEHAIL / "curves.csv").query("mode == 'divvy'").sort_values("min")
    fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
    ax.fill_between(curve["min"], curve.lo, curve.hi, color=plots.DIVVY, alpha=.18, label="95% interval")
    ax.plot(curve["min"], curve.pct, color=plots.DIVVY)
    ax.axvline(0, color=plots.PAL["ink2"], linestyle=":", label="Rain starts")
    ax.axhline(0, color="0.5", lw=.7)
    ax.set_xticks(range(-120, 301, 60))
    ax.set(xlabel="Minutes from rain onset", ylabel="Departures vs baseline (%)",
           title="Divvy departures drop after rain begins")
    ax.legend(frameon=False)
    
    return fig


# -------- 2: Hourly departures and dry-weather references ----------


# count departure by hour, bike type and membership at docks that served both bike types that month
def hourly_departures(): 
    parts, audit = [], []
    for month in pd.period_range(paths.WINDOW[0], pd.Timestamp(paths.WINDOW[1]) - pd.Timedelta(days=1), freq="M"): 
        rides  = pd.read_parquet(SLIM / f"{month}.parquet", columns=["started_at", "bike", "skey", "s_rack", "rider"])
        docks  = rides.loc[rides.bike.isin(BIKES) & rides.skey.notna() & ~rides.s_rack].copy()
        both   = docks.groupby("skey").bike.nunique()
        sample = docks[docks.skey.isin(both[both == 2].index)].copy()
        counts = sample.groupby(["bike", "rider"]).size() 
        audit.append(dict(month=str(month), cleaned=len(rides), docked=len(docks), eligible=len(sample),
                          classic=int(sample.bike.eq("classic").sum()), ebike=int(sample.bike.eq("ebike").sum())))
        assert counts.sum() == len(sample)
        hours = pd.date_range(month.start_time, (month + 1).start_time, freq="h", inclusive="left")
        for group, subset in [("all", sample), *sample.groupby("rider")]: 
            by_hour = subset.groupby([subset.started_at.dt.floor("h"), "bike"]).size().unstack(fill_value=0)
            by_hour = by_hour.reindex(index=hours, columns=BIKES, fill_value=0)
            assert by_hour.sum().sum() == len(subset) 
            parts.append(by_hour.rename_axis("hour").assign(rider=group).reset_index())
    return pd.concat(parts, ignore_index=True), pd.DataFrame(audit)


# Align departures with hourly weather & identify snow-free daytime comparisons
def weather_panel(counts):
    weather = load().set_index("time_local")
    # (rain and snow accumulate over the preceding hour. Temperature is instantaneous)
    exposure = weather[["rain", "snowfall"]].shift(-1, freq="h").join(weather.temperature_2m)
    data = counts.join(exposure, on="hour", validate="many_to_one").dropna()
    data = data[data.hour.dt.hour.between(6, 23) & data.snowfall.eq(0)].copy()
    data["month"]     = data.hour.dt.to_period("M")
    data["clock"]     = data.hour.dt.hour
    data["weekend"]   = data.hour.dt.weekday.ge(5) | data.hour.dt.normalize().isin(HOL)
    data["temp_band"] = np.floor(data.temperature_2m / 5)
    return data


# Find comparable dry hours to calculate expected departures
def matched_hours(panel): 
    keys = ["rider", "month", "clock", "weekend", "temp_band"]
    dry = panel[panel.rain.eq(0)].groupby(keys)[BIKES]
    reference = dry.mean().add_suffix("_dry").assign(n_dry=dry.size())
    return panel[panel.rain.ge(0.1)].join(reference, on=keys)


# -------- 3: Classic and electric bike departures --------


# Compare bike counts and electric share with their dry references
def effects(hours, seed=401):
    pairs  = hours.loc[hours.n_dry.ge(3)]
    cols   = ["classic", "ebike", "classic_dry", "ebike_dry"]
    months = pairs.groupby("month")[cols].sum().to_numpy()
    if len(months) < 3:
        raise ValueError("Insufficient matched calendar months")
    def contrasts(totals):
        c, e, cd, ed = totals.T
        return 100 * np.array([(c + e) / (cd + ed) - 1, c / cd - 1, e / ed - 1,
                               e / (c + e) - ed / (cd + ed)]).T
    draws = np.random.default_rng(seed).integers(len(months), size=(2000, len(months)))
    lo, hi = np.quantile(contrasts(months[draws].sum(axis=1)), [0.025, 0.975], axis=0)
    return pd.DataFrame(dict(estimate=contrasts(months.sum(axis=0)), low=lo, high=hi,
                             hours=len(pairs), months=len(months)), index=["Total (%)", "Classic (%)", "Electric (%)", "Electric share (pp)"])


# plot paired departure changes for : bike types / rider groups at each rain stage.
def persistence_chart(result, sizes, groups, colors, title): 
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    stages = list(sizes.columns)
    positions = np.arange(len(stages))
    for bike, color, offset in zip(groups, colors, [-.17, .17]): 
        rows = result.loc[[f"{bike}: {stage}" for stage in stages]]
        intervals = [rows.estimate - rows.low, rows.high - rows.estimate]
        ax.barh(positions + offset, rows.estimate, height=.28, color=color, label=bike, xerr=intervals, error_kw={"ecolor": plots.PAL["ink"], "capsize": 3, "elinewidth": 1})
        for y, value in zip(positions + offset, rows.estimate):
            ax.text(.6, y, f"{value:+.1f}%", va="center")
    ax.axvline(0, color=plots.PAL["ink2"], lw=.8)
    ax.set(yticks=positions, yticklabels=["Rain begins", "Rain continues", "First dry hour"], xlabel="Change versus matched dry hours (%)", title=plots.headline(title))
    ax.set_xlim(right=7)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.18), ncol=2)
    return fig


# ---------  4: Occasional riders and members --------


# Compare groups at matched rain rates. 
def season_clock_contrast(network, question, minimum=5, seed=401): 
    data = network.loc[network.n_dry.ge(3)].copy()
    if question == "season":
        groups = ["Winter", "Spring", "Summer", "Autumn"]
        season_number = (data.hour.dt.month % 12) // 3
        data["group"] = season_number.map(dict(enumerate(groups)))
    elif question == "daypart":
        groups = ["Morning (06-09)", "Midday (10-13)", "Afternoon (14-17)", "Evening (18-23)"]
        data["group"] = pd.cut(data.clock, [5, 9, 13, 17, 23], labels=groups)
    elif question == "membership":
        groups = ["Casual", "Member"]
        data = data[data.rider.isin(["casual", "member"])].copy()
        assert not data.duplicated(["hour", "rider"]).any()
        paired = data.groupby("hour").rider.transform("size").eq(2)
        data = data[paired].copy()
        data["group"] = data.rider.str.capitalize()
    else:
        raise ValueError("Unknown comparison")
    sizes = data.groupby(["rain", "group"]).size().unstack(fill_value=0)[groups]
    sizes = sizes[sizes.min(axis=1).ge(minimum)]
    if sizes.empty:
        raise ValueError("No shared rain rates")
    weights = sizes.sum(axis=1) / sizes.to_numpy().sum()
    data    = data[data.rain.isin(sizes.index)]
    months  = sorted(data.month.unique())
    grid    = pd.MultiIndex.from_product([months, sizes.index, groups], names=["month", "rain", "group"])
    columns = ["classic", "ebike", "classic_dry", "ebike_dry"]
    sums    = data.groupby(grid.names)[columns].sum().reindex(grid, fill_value=0)
    values  = sums.to_numpy().reshape(len(months), len(sizes), len(groups), 4)

    if question == "daypart": 
        from itertools import combinations
        pairs = list(combinations(range(len(groups)), 2))
    else:
        pairs = [(0, 1)] if question == "membership" else [(0, 2)]  # seasons: winter minus summer

    def contrast(t):
        classic, electric, classic_dry, electric_dry = np.moveaxis(t, -1, 0)
        total, dry = classic + electric, classic_dry + electric_dry
        rates = total / dry - 1
        group_effects = 100 * weights.to_numpy() @ rates
        return np.r_[group_effects, [group_effects[a] - group_effects[b] for a, b in pairs]]

    estimate = contrast(values.sum(axis=0))
    # Positive month weights preserve sparse common support in every Bayesian bootstrap draw
    draws = np.random.default_rng(seed).exponential(size=(4000, len(months)))
    sampled = np.array([contrast(np.einsum("m,mijk->ijk", draw, values)) for draw in draws])
    # The evening result was selected in the original seven-comparison analysis
    tail = .025 / 7 if question == "daypart" else .0125
    low, high = np.quantile(sampled, [tail, 1 - tail], axis=0)
    labels = groups + [f"{groups[a]} minus {groups[b]} (pp)" for a, b in pairs]
    return pd.DataFrame(dict(estimate=estimate, low=low, high=high), index=labels), sizes




# -------- 5 : Seasonal departure shortfalls --------


# Plot departure shortfall for each groups 
def shortfall_chart(rows, labels, colors, title):  
    fig, ax   = plt.subplots(figsize=(8, 2.7), layout="constrained")
    missing   = -rows.estimate
    intervals = [rows.high - rows.estimate, rows.estimate - rows.low]
    bars      = ax.barh(labels, missing, color=colors, height=.5, xerr=intervals, error_kw={"capsize": 4, "elinewidth": 1})
    ax.bar_label(bars, labels=[f"{x:.1f}%" for x in missing], label_type="center", bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set(xlim=(0, max(-rows.low)*1.1), xlabel="Fewer departures than in comparable dry hours (%)", title=plots.headline(title))
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    return fig



# -------- shared methods for comparing rain stages --------


# Label first rainy / continuing rainy / first dry hours  and attach a sustained-dry reference
def sequence_hours(panel, riders=("all",)): 
    data = panel.loc[panel.rider.isin(riders)].copy()
    weather = load().set_index("time_local")
    # Accumulation ending at the start of this hour describes its preceding hour
    data = data.join(weather[["rain", "snowfall"]].add_prefix("previous_"), on="hour")
    data = data[data.previous_snowfall.eq(0)]
    dry = data.rain.eq(0)
    prev_dry = data.previous_rain.eq(0)
    prev_wet = data.previous_rain.ge(.1)
    keys = ["rider", "month", "clock", "weekend", "temp_band"]
    baseline = data[dry & prev_dry].groupby(keys)[BIKES]
    refs = baseline.mean().add_suffix("_dry").assign(n_dry=baseline.size())
    masks = {"First rainy hour": data.rain.ge(.1) & prev_dry,
             "Continuing rain" : data.rain.ge(.1) & prev_wet,
             "First dry hour"  : dry & prev_wet}
    return pd.concat([data[mask].join(refs, on=keys).assign(stage=name) for name, mask in masks.items()])


# Compare the three stages at same mix of rain rates : overall / by bike / by rider type
def intensity_standardized(panel, minimum=5, seed=401, bikes=False, membership=False):
    if bikes and membership:
        raise ValueError("Choose a bike-type or membership comparison")
    riders = ("casual", "member") if membership else ("all",)
    data = sequence_hours(panel, riders=riders).query("n_dry >= 3").copy()
    data["mm"] = data.rain.where(data.rain.gt(0), data.previous_rain)
    stages = ["First rainy hour", "Continuing rain", "First dry hour"]
    if membership:
        data["actual"] = data.classic + data.ebike
        data["dry"] = data.classic_dry + data.ebike_dry
        index  = ["hour", "month", "mm", "stage"]
        paired = data.pivot(index=index, columns="rider", values=["actual", "dry"])
        paired = paired.reindex(columns=pd.MultiIndex.from_product([["actual", "dry"], riders], names=paired.columns.names)).dropna()
        paired.columns = [f"{rider}_{measure}" for measure, rider in paired.columns]
        data = paired.reset_index()
    sizes = data.groupby(["mm", "stage"]).size().unstack(fill_value=0)[stages]
    sizes = sizes[sizes.min(axis=1).ge(minimum)]
    if sizes.empty:
        raise ValueError("No shared rain intensities")
    weights = sizes.iloc[:, 0] / sizes.iloc[:, 0].sum()
    data    = data[data.mm.isin(weights.index)].copy()
    if not membership:
        data["actual"] = data.classic + data.ebike
        data["dry"] = data.classic_dry + data.ebike_dry
    months = sorted(data.month.unique())
    grid = pd.MultiIndex.from_product([months, weights.index, stages], names=["month", "mm", "stage"])
    columns = ["classic","classic_dry","ebike","ebike_dry"] if bikes else ["actual","dry"]
    if membership:
        columns = ["casual_actual", "casual_dry", "member_actual", "member_dry"]
    sums = data.groupby(grid.names)[columns].sum().reindex(grid, fill_value=0)
    values = sums.to_numpy().reshape(len(months), len(weights), 3, len(columns))

    def estimate(totals):
        rates   = totals[..., ::2] / totals[..., 1::2] - 1
        changes = 100 * (rates * weights.to_numpy()[:, None, None]).sum(axis=0)
        if not (bikes or membership): 
            overall = changes[:, 0]
            return np.r_[overall, overall[1] - overall[0]]
        first, second = changes.T
        gap = first - second if membership else second - first
        return np.r_[first, second, gap, gap[1] - gap[0]]

    point = estimate(values.sum(axis=0))
    rng = np.random.default_rng(seed)
    draws = []
    for indices in rng.integers(len(months), size=(3000, len(months))):
        totals = values[indices].sum(axis=0)
        if (totals[..., 1::2] > 0).all(): 
            draws.append(estimate(totals))
    if len(draws) < 2700: 
        raise ValueError("Insufficient bootstrap overlap")
    quantiles = [.0125, .9875] if membership else [.025, .975]
    lo, hi = np.quantile(draws, quantiles, axis=0)
    labels = stages + ["Continuing minus first (pp)"]
    if membership or bikes: 
        groups = ["Casual", "Member"] if membership else ["Classic", "Electric"]
        labels = [f"{group}: {stage}" for group in groups + ["Gap"] for stage in stages]
        labels.append("Gap widening")
    return pd.DataFrame(dict(estimate=point, low=lo, high=hi), index=labels), sizes
