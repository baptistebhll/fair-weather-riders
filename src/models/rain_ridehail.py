"""RQ1: Divvy and ride-hail trips around rain onsets. The design is in results.ipynb, section 5.

An event study on the 1-minute rain onsets (src/data/rain/rain_1min.py) in 15-min bins, because the portal rounds ride-hail
start times to the nearest 15 min. A bin is "clean" if no gauge is wet within +-3 h. `main()` writes small CSV tables to
data/processed/rain_ridehail/ (~10 s once the onsets exist); the figure and table functions below read them, and `ensure()`
runs `main()` once if they are missing.

On top of the % curves, the tables give:
- trips in numbers: Divvy trips lost and ride-hail trips gained per storm, against the storm's own counterfactual, and
  the most the lost Divvy trips can explain of the ride-hail gain;
- a placebo: the same clock times on dry days of the same year, month and day type, which should show no effect;
- the effect by rain intensity, day type, time of day and year;
- rain ends: how fast both modes return to a dry day once the rain stops;
- ride-hail prices and trips around the onset: fare per trip and per mile, trip length, speed, pooled share;
- ride-hail trips by distance band (which trips does the rain add?), tips, and the fare per trip within a band.

Run from the repository root:  python -m src.models.rain_ridehail
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.panels import storms
from src.data.rain import rain_1min
from src.data.ridehail import portal_tnp
from src.utils import paths, plots

OUT = paths.RAIN_RIDEHAIL

YEARS = rain_1min.YEARS
MODES = storms.MODES
WINDOWS = [("-120 to -30", -8, -2), ("-30 to 0", -2, 0), ("0 to 15", 0, 1), ("15 to 30", 1, 2), ("30 to 60", 2, 4),
           ("60 to 120", 4, 8), ("120 to 240", 8, 16)]               # (minutes, lo, hi) in 15-min bins, lo <= j < hi
MAIN = ("30 to 120", 2, 8)                                             # the window of the groups and prices
AFTER = (0, 16)                                                        # bins summed for trips lost / gained: 0 to 240 min
PRE = (-8, -3)                                                         # the storm's own level: 120 to 30 min before
END_WINDOWS = [("-120 to -60", -8, -4), ("-60 to 0", -4, 0), ("0 to 30", 0, 2), ("30 to 60", 2, 4), ("60 to 120", 4, 8),
               ("120 to 240", 8, 16)]                                  # around rain ends, against a dry day only
END_DRY = 240                                                          # rain ends kept: >= 4 h dry afterwards
BANDS = {"0-1": "d0_1", "1-2": "d1_2", "2-5": "d2_5", "5+": "d5"}      # portal distance band -> column name
TIPS = {"tip_trip": "tip per trip", "tipped": "share of trips with a tip", "tip_fare": "tip per dollar of fare"}
RATIOS = {"fare_trip": "fare per trip", "fare_mile": "fare per mile", "miles_trip": "miles per trip",
          "mins_trip": "minutes per trip", "mph": "speed (mph)", "shared": "pooled share"}


def pct(x):
    """Log effect to % change."""
    return 100 * np.expm1(x)


# --------------------------------------------------------------------------------------------------- event bins
def event_bins(P: pd.DataFrame, onsets: pd.DataFrame, ycols=None, keep=(), own: bool = True) -> pd.DataFrame:
    """Per onset, bins j = -10..+20 around the onset bin, each y minus its mean over j in PRE (kept as pre_<y>).
    With own=False, y stays the deviation from the dry-day reference (pre_<y> = 0). Columns in keep are carried along."""
    ycols = list(ycols or [f"y_{m}" for m in MODES])
    rows = []
    for t in onsets.t:
        t0 = t.round("15min")
        if t0 not in P.index:
            continue
        w = P.loc[t0 - pd.Timedelta("150min"): t0 + pd.Timedelta("300min"), ycols + list(keep)].copy()
        w["j"] = ((w.index - t0) / pd.Timedelta("15min")).astype(int)
        pre = w[(w.j >= PRE[0]) & (w.j <= PRE[1])]
        for c in ycols:
            w[f"pre_{c}"] = pre[c].mean() if own else 0.0
            w[c] -= w[f"pre_{c}"]
        w["event"], w["date"] = t, t.normalize()
        rows.append(w.reset_index(drop=True))
    return pd.concat(rows, ignore_index=True)


def boot_dates(E: pd.DataFrame, col: str, rng, n: int = 2000):
    """Mean of col over onsets and a percentile 95% CI from resampling dates (E has one row per onset)."""
    g = E.groupby("date")[col].agg(["sum", "size"])
    s, k = g["sum"].values, g["size"].values
    i = rng.integers(0, len(g), (n, len(g)))
    bs = s[i].sum(1) / k[i].sum(1)
    return s.sum() / k.sum(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def effects(B: pd.DataFrame, windows, rng, cols=None) -> pd.DataFrame:
    """Per outcome and window (label, lo, hi): mean over onsets of the mean y over lo <= j < hi, in %, with a 95% CI.
    cols maps an outcome name to its y column (default: the two modes)."""
    cols = cols or {m: f"y_{m}" for m in MODES}
    rows = []
    for m, c in cols.items():
        if c not in B or not B[c].notna().any():
            continue
        for lab, lo, hi in windows:
            E = B[(B.j >= lo) & (B.j < hi)].groupby(["event", "date"])[c].mean().reset_index().dropna()
            if E.empty:
                continue
            mu, a, b = boot_dates(E, c, rng)
            rows.append(dict(mode=m, window=lab, pct=pct(mu), lo=pct(a), hi=pct(b), onsets=len(E)))
    return pd.DataFrame(rows)


def summary(W: pd.DataFrame, windows=WINDOWS) -> pd.DataFrame:
    """Divvy and ride-hail effect per window, in %, with 95% CIs."""
    t = W.assign(effect=W.apply(lambda r: f"{r.pct:+.1f} [{r.lo:+.1f}, {r.hi:+.1f}]", axis=1), mode=W["mode"].map(MODES))
    return t.pivot(index="window", columns="mode", values="effect").reindex([w[0] for w in windows])


# --------------------------------------------------------------------------------------------------- trips in numbers
def excess(B: pd.DataFrame, m: str, lo: int = AFTER[0], hi: int = AFTER[1]) -> pd.DataFrame:
    """Per storm with every bin of lo <= j < hi: trips of mode m above (+) or below (-) the storm's counterfactual, and
    the counterfactual, summed over the bins. The counterfactual of a bin is its dry-day mean scaled by the storm's own
    level before the rain: (e + 1) exp(pre_y) - 1, the inverse of y = log(n + 1) - log(e + 1)."""
    A = B[(B.j >= lo) & (B.j < hi)]
    cf = (A[f"e_{m}"] + 1) * np.exp(A[f"pre_y_{m}"]) - 1
    g = A.assign(excess=A[m] - cf, cf=cf).groupby(["event", "date"])
    X = g[["excess", "cf"]].sum(min_count=1)
    return X[g["excess"].count() == hi - lo].reset_index()        # every bin has a count and a dry-day reference


def trips_moved(B: pd.DataFrame, rng, lo: int = AFTER[0], hi: int = AFTER[1]) -> pd.DataFrame:
    """Per mode, the mean over storms of the trips above (+) or below (-) the counterfactual, summed over
    lo <= j < hi, with a 95% CI; expected is the mean counterfactual."""
    rows = []
    for m in MODES:
        X = excess(B, m, lo, hi)
        if X.empty:
            continue
        mu, a, b = boot_dates(X, "excess", rng)
        rows.append(dict(mode=m, trips=mu, lo=a, hi=b, expected=X.cf.mean(), onsets=len(X)))
    return pd.DataFrame(rows)


def substitution(B: pd.DataFrame, rng, n: int = 2000, lo: int = AFTER[0], hi: int = AFTER[1]) -> pd.DataFrame:
    """The most the lost Divvy trips can explain of the extra ride-hail trips: (Divvy trips lost) / (ride-hail trips
    gained), over the storms with both series, with a 95% CI from resampling dates. It is an upper bound: it assumes
    every lost Divvy trip became a ride-hail trip."""
    X = excess(B, "divvy", lo, hi).merge(excess(B, "rh", lo, hi), on=["event", "date"], suffixes=("_divvy", "_rh"))
    d = X.groupby("date")[["excess_divvy", "excess_rh"]].sum()
    i = rng.integers(0, len(d), (n, len(d)))
    r = -d.excess_divvy.values[i].sum(1) / d.excess_rh.values[i].sum(1)
    return pd.DataFrame([dict(share=-d.excess_divvy.sum() / d.excess_rh.sum(), lo=np.percentile(r, 2.5),
                              hi=np.percentile(r, 97.5), divvy=X.excess_divvy.mean(), rh=X.excess_rh.mean(),
                              onsets=len(X))])


# --------------------------------------------------------------------------------------------------- placebo
def placebo_onsets(P: pd.DataFrame, onsets: pd.DataFrame, rng, k: int = 5) -> pd.DataFrame:
    """For each onset, up to k fake onsets at the same clock time on other days of the same year, month and day type
    whose whole window (-150 to +300 min) is clean, i.e. no rain within 3 h of any bin."""
    days = P.groupby("day")[["year", "month", "daytype"]].first()
    ok = P["clean"].astype(bool)
    rows = []
    for t in onsets.t:
        t0, d0 = t.round("15min"), t.normalize()
        if d0 not in days.index:
            continue
        clock = t0 - d0
        y, m, dt = days.loc[d0, ["year", "month", "daytype"]]
        cand = days[(days.year == y) & (days.month == m) & (days.daytype == dt) & (days.index != d0)].index
        good = [d + clock for d in cand
                if ok.loc[d + clock - pd.Timedelta("150min"): d + clock + pd.Timedelta("300min")].all()]
        for t1 in rng.permutation(np.array(good, dtype="datetime64[ns]"))[:k]:
            rows.append(dict(t=pd.Timestamp(t1), real=t))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------------- groups
def groups(onsets: pd.DataFrame) -> dict[str, dict[str, set]]:
    """Onset groups: rain in the first hour (terciles), day type, time of day and year."""
    o = onsets.copy()
    o["wknd"] = (o.t.dt.dayofweek >= 5) | o.t.dt.normalize().isin(storms.HOL)
    h = o.t.dt.hour
    o["tod"] = np.select([h < 10, h < 15, h < 19], ["06-10 morning rush", "10-15 midday", "15-19 evening rush"],
                         "19-21 evening")
    q = o.acc60_in.quantile([1 / 3, 2 / 3]).values
    mm = 25.4 * q
    o["rain"] = np.select([o.acc60_in <= q[0], o.acc60_in <= q[1]],
                          [f"light (< {mm[0]:.1f} mm)", f"medium ({mm[0]:.1f}-{mm[1]:.1f} mm)"], f"heavy (> {mm[1]:.1f} mm)")
    o["year"] = o.t.dt.year
    out = {}
    for name, col in [("rain in first hour", "rain"), ("day type", "wknd"), ("time of day", "tod"), ("year", "year")]:
        lab =o[col].map({True: "weekend / holiday", False: "weekday"}) if col == "wknd" else o[col].astype(str)
        out[name] = {g: set(o.t[lab == g]) for g in sorted(lab.unique())}
    return out


def by_group(B: pd.DataFrame, G: dict[str, dict[str, set]], rng, window=MAIN) -> pd.DataFrame:
    """Effect over one window per onset group, for both modes."""
    rows = []
    for name, gs in G.items():
        for g, ev in gs.items():
            W = effects(B[B.event.isin(ev)], [window], rng)
            rows.append(W.assign(split=name, group=g))
    return pd.concat(rows, ignore_index=True)


# --------------------------------------------------------------------------------------------------- prices
def ratios(F: pd.DataFrame) -> pd.DataFrame:
    """Ride-hail ratios per 15-min bin from the portal sums. Fare, miles and seconds are each averaged over the trips
    that report them. Zero or missing ratios are NaN."""
    R = pd.DataFrame({
        "fare_trip": F.s_fare / F.n_fare,
        "fare_mile": F.s_fare / F.s_miles,
        "miles_trip": F.s_miles / F.n_miles,
        "mins_trip": F.s_secs / F.n_secs / 60,
        "mph": F.s_miles / (F.s_secs / 3600),
        "shared": F.n_shared / F.n,
    })
    return R.where(R > 0).replace(np.inf, np.nan)


# --------------------------------------------------------------------------------------------------- distance and tips
def band_tables(D: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """From the distance-band sums (portal_tnp.load_dist15): trips per 15-min bin and band (columns of BANDS), and
    ratios per bin: tip per trip, share of trips with a tip, tip per dollar of fare, and fare per trip in each band
    (fare_<band>), which compares trips of similar length."""
    D = D.assign(band=D.dist.map(BANDS))
    N = D.pivot_table(index="t", columns="band", values="n", aggfunc="sum").reindex(columns=list(BANDS.values()))
    S = D.groupby("t")[["n_tip", "s_tip", "n_tipped", "s_fare"]].sum()
    R = pd.DataFrame({"tip_trip": S.s_tip / S.n_tip, "tipped": S.n_tipped / S.n_tip, "tip_fare": S.s_tip / S.s_fare})
    F = D.pivot_table(index="t", columns="band", values=["s_fare", "n_fare"], aggfunc="sum")
    for b in BANDS.values():
        R[f"fare_{b}"] = F["s_fare"][b] / F["n_fare"][b]
    return N.fillna(0), R.where(R > 0).replace(np.inf, np.nan)


def band_trips(B: pd.DataFrame, rng, bands=tuple(BANDS.values()), n: int = 2000) -> pd.DataFrame:
    """Per distance band: ride-hail trips gained per storm in the first 4 h (95% CI), the trips expected without rain,
    and the band's share of the gain (95% CI) next to its share of the expected trips. Storms with every band."""
    bands = list(bands)
    X = None
    for b in bands:
        x = excess(B, b).rename(columns={"excess": b, "cf": f"cf_{b}"})
        X = x if X is None else X.merge(x, on=["event", "date"])
    d = X.groupby("date")[bands].sum()
    i = rng.integers(0, len(d), (n, len(d)))
    tot = d.values.sum(1)
    cf = X[[f"cf_{b}" for b in bands]].sum()
    rows = []
    for b in bands:
        mu, a, h = boot_dates(X, b, rng)
        bs = d[b].values[i].sum(1) / tot[i].sum(1)
        rows.append(dict(band=b, trips=mu, lo=a, hi=h, expected=X[f"cf_{b}"].mean(), share=d[b].sum() / tot.sum(),
                         share_lo=np.percentile(bs, 2.5), share_hi=np.percentile(bs, 97.5),
                         expected_share=cf[f"cf_{b}"] / cf.sum(), onsets=len(X)))
    return pd.DataFrame(rows)


def distance_and_tips(P: pd.DataFrame, on: pd.DataFrame, rng, o) -> None:
    """Ride-hail by distance band and tips around the onsets; writes dist_* and tips_* tables."""
    D = portal_tnp.load_dist15()
    if D.empty:
        print("\nno distance-band data: python -m src.data.ridehail.portal_tnp links dist15")
        return
    N, R = band_tables(D)
    Y, Z = storms.count_deviations(P, N), storms.ratio_deviations(P, R.reindex(P.index))
    bands = list(BANDS.values())
    B = event_bins(P.join(Y).join(Z), on,
                   ycols=[f"y_{b}" for b in bands] + list(Z.columns), keep=bands + [f"e_{b}" for b in bands])
    wins, bins = WINDOWS + [MAIN], [(j, j, j + 1) for j in sorted(B.j.unique())]
    for name, cols in [("dist", {b: f"y_{b}" for b in bands}), ("tips", {c: f"y_{c}" for c in R.columns})]:
        effects(B, wins, rng, cols).to_csv(o / f"{name}_windows.csv", index=False)
        C = effects(B, bins, rng, cols)
        C.assign(min=15 * C.window).to_csv(o / f"{name}_curves.csv", index=False)
    T = band_trips(B, rng)
    T.to_csv(o / "dist_trips.csv", index=False)
    print("\nride-hail trips gained per storm by distance band:\n", T.round(3).to_string(index=False))
    W = pd.read_csv(o / "tips_windows.csv")
    print("\ntips and fares,", MAIN[0], "min:\n", W[W.window == MAIN[0]].round(1).to_string(index=False))


# --------------------------------------------------------------------------------------------------- plots
def plot_curves(curves: pd.DataFrame, ax=None, title="Trips around rain onsets"):
    """Mean Divvy and ride-hail curves (% vs a dry day) by minutes from onset, with 95% CI bands."""
    from src.utils.plots import DIVVY, PAL, RIDEHAIL
    ax = ax or plt.subplots(figsize=(8, 4))[1]
    for m, col in [("divvy", DIVVY), ("rh", RIDEHAIL)]:
        c = curves[curves["mode"] == m].sort_values("min")
        if c.empty:
            continue
        ax.plot(c["min"], c.pct, color=col, lw=2, marker="o", ms=3, label=MODES[m])
        ax.fill_between(c["min"], c.lo, c.hi, color=col, alpha=0.18, lw=0)
    ax.axvline(0, color=PAL["ink"], lw=0.8, ls=":")
    ax.axhline(0, color=PAL["ink3"], lw=0.8)
    ax.set(xlim=(-150, 300), xlabel="minutes from the first rain (15-min bin centres)", ylabel="% vs a dry day",
           title=title)
    ax.legend(loc="lower left")
    return ax


# --------------------------------------------------------------------------------------------------- main
def main():
    """Run the event study and write its tables."""
    o = paths.out(OUT)
    if not rain_1min.onsets_path().exists():
        rain_1min.build()
    wet = rain_1min.load_minutes(["wet"]).wet
    F = portal_tnp.load_city15_full()
    P = storms.panel(F.n.rename("rh"), storms.divvy_counts(YEARS), wet)
    on = rain_1min.load_onsets(YEARS)
    on = on[on.t.dt.normalize().isin(set(P.day))].reset_index(drop=True)
    keep = [c for m in MODES for c in (m, f"e_{m}")]
    B = event_bins(P, on, keep=keep)
    rng = np.random.default_rng(11)

    W = effects(B, WINDOWS, rng)
    W.to_csv(o / "windows.csv", index=False)
    C = effects(B, [(j, j, j + 1) for j in sorted(B.j.unique())], rng)
    C.assign(min=15 * C.window).to_csv(o / "curves.csv", index=False)
    print(summary(W).to_string())

    T = trips_moved(B, rng)
    T.to_csv(o / "trips_moved.csv", index=False)
    print("\ntrips per storm, 0 to 240 min after the onset:\n", T.round(0).to_string(index=False))
    S = substitution(B, rng)
    S.to_csv(o / "substitution.csv", index=False)
    print("\nshare of the extra ride-hail trips the lost Divvy trips could explain:\n", S.round(3).to_string(index=False))

    fake = placebo_onsets(P, on, rng)
    BP = event_bins(P, fake)
    WP = effects(BP, WINDOWS, rng)
    WP.to_csv(o / "placebo_windows.csv", index=False)
    CP = effects(BP, [(j, j, j + 1) for j in sorted(BP.j.unique())], rng)
    CP.assign(min=15 * CP.window).to_csv(o / "placebo_curves.csv", index=False)
    print(f"\nplacebo ({len(fake)} fake onsets):\n", summary(WP).to_string())

    E = rain_1min.ends(rain_1min.load_minutes(["wet", "precip_in"]))
    E = E[(E.dry_after_min >= END_DRY) & E.t.dt.normalize().isin(set(P.day))].reset_index(drop=True)
    E.to_csv(o / "ends.csv", index=False)
    BE = event_bins(P, E, own=False)
    WE = effects(BE, END_WINDOWS, rng)
    WE.to_csv(o / "end_windows.csv", index=False)
    CE = effects(BE, [(j, j, j + 1) for j in sorted(BE.j.unique())], rng)
    CE.assign(min=15 * CE.window).to_csv(o / "end_curves.csv", index=False)
    print(f"\nrain ends ({len(E)}), vs a dry day:\n",
          summary(WE, END_WINDOWS).to_string())

    G = by_group(B, groups(on), rng)
    G.to_csv(o / "groups.csv", index=False)
    print("\nby group,", MAIN[0], "min:\n", G[["split", "group", "mode", "pct", "lo", "hi", "onsets"]].round(1)
          .to_string(index=False))

    if len(F):
        Y = storms.ratio_deviations(P, ratios(F).reindex(P.index))
        BR = event_bins(P.join(Y), on, ycols=list(Y.columns))
        cols = {k: f"y_{k}" for k in RATIOS}
        R = effects(BR, WINDOWS + [MAIN], rng, cols)
        R.to_csv(o / "ridehail_ratios.csv", index=False)
        CR = effects(BR, [(j, j, j + 1) for j in sorted(BR.j.unique())], rng, cols)
        CR.assign(min=15 * CR.window).to_csv(o / "ridehail_ratio_curves.csv", index=False)
        print("\nride-hail trips,", MAIN[0], "min:\n", R[R.window == MAIN[0]].round(1).to_string(index=False))
    distance_and_tips(P, on, rng, o)


# =================================================================================================== figures and tables
NAMES = {"divvy": "Divvy", "rh": "Ride-hail"}
COLORS = {"divvy": plots.DIVVY, "rh": plots.RIDEHAIL}
TABLES = ["windows", "curves", "trips_moved", "substitution", "placebo_windows", "placebo_curves", "groups",
          "ridehail_ratios", "ridehail_ratio_curves", "end_windows", "end_curves"]
DIST_TABLES = ["dist_windows", "dist_curves", "dist_trips", "tips_windows", "tips_curves"]


def ensure(force: bool = False) -> None:
    """Run the event study if one of its tables is missing (or if force). The distance and tip tables need the
    distance-band download (portal_tnp links dist15); without it those sections are skipped."""
    if force or not all((OUT / f"{t}.csv").exists() for t in TABLES):
        main()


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
    plot_curves(read("curves"), ax=axs[0],
                         title=f"Around rain onsets (Divvy {n['divvy']}, ride-hail {n['rh']} storms)")
    plot_curves(read("placebo_curves"), ax=axs[1], title="Placebo: same clock time on dry days")
    axs[1].set_ylabel("")
    axs[1].get_legend().remove()
    return fig


def windows_table(placebo: bool = False) -> pd.DataFrame:
    """Effect per window after the onset, both modes, as text with 95% CIs."""
    W = read("placebo_windows" if placebo else "windows")
    W = W.assign(effect=W.apply(fmt, axis=1), mode=W["mode"].map(NAMES))
    T = W.pivot(index="window", columns="mode", values="effect").reindex([w[0] for w in WINDOWS])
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
    R = read("ridehail_ratios").query("window == @MAIN[0]").set_index("mode").reindex(list(LABELS))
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
    order = [w[0] for w in WINDOWS if w[0] not in ("-120 to -30",)] + [MAIN[0]]
    return R.pivot(index="measure", columns="window", values="effect").reindex(columns=order) \
        .reindex([LABELS[k] for k in LABELS])


# --------------------------------------------------------------------------------------------------- 5. rain ends
def end_curves():
    """Divvy and ride-hail around the end of the rain, against a dry day (no storm's own level: it is raining before)."""
    C = read("end_curves")
    n = int(read("end_windows").onsets.max())
    ax = plot_curves(C, title=plots.headline(f"When the rain stops ({n} rain ends with at least 4 dry hours after)"))
    ax.set_xlabel("minutes from the end of the rain (15-min bin centres)")
    ax.set_xlim(-120, 240)
    ax.legend(loc="lower right")
    return ax.figure


def end_table() -> pd.DataFrame:
    """Effect per window around the end of the rain, against a dry day."""
    W = read("end_windows")
    W = W.assign(effect=W.apply(fmt, axis=1), mode=W["mode"].map(NAMES))
    return W.pivot(index="window", columns="mode", values="effect") \
        .reindex([w[0] for w in END_WINDOWS]).rename_axis("minutes from the end of the rain")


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
    W = read("dist_windows").query("window == @MAIN[0]").set_index("mode").reindex(list(BAND_LABELS))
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
    W = read("dist_windows").query("window == @MAIN[0]").set_index("mode")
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
    W = read("tips_windows").query("window == @MAIN[0]").set_index("mode").reindex(list(TIP_LABELS))
    fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
    _dots(ax, W, TIP_LABELS, plots.RIDEHAIL, "% vs a dry day, 30-120 min after the onset")
    ax.set_title(plots.headline("Tips and fares of comparable trips in the rain"))
    return fig


if __name__ == "__main__":
    main()
