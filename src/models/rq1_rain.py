"""RQ1, rain: Divvy and ride-hail trips around rain onsets. The design is in results.ipynb, 7.1.

An event study on the 1-minute rain onsets (src/data/rain/rain_1min.py) in 15-min bins, because the portal rounds ride-hail
start times to the nearest 15 min. A bin is "clean" if no gauge is wet within +-3 h.

On top of the % curves, the module gives:
- trips in numbers: Divvy trips lost and ride-hail trips gained per storm, against the storm's own counterfactual, and
  the most the lost Divvy trips can explain of the ride-hail gain;
- a placebo: the same clock times on dry days of the same year, month and day type, which should show no effect;
- the effect by rain intensity, day type, time of day and year;
- ride-hail prices and trips around the onset: fare per trip and per mile, trip length, speed, pooled share.

Run from the repository root:  python -m src.models.rq1_rain        (~10 s once the onsets exist; data/processed/rq1_rain/)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.panels import storms
from src.data.rain import rain_1min
from src.data.ridehail import portal_tnp
from src.utils import paths

YEARS = rain_1min.YEARS
MODES = storms.MODES
WINDOWS = [("-120 to -30", -8, -2), ("-30 to 0", -2, 0), ("0 to 15", 0, 1), ("15 to 30", 1, 2), ("30 to 60", 2, 4),
           ("60 to 120", 4, 8), ("120 to 240", 8, 16)]               # (minutes, lo, hi) in 15-min bins, lo <= j < hi
MAIN = ("30 to 120", 2, 8)                                             # the window of the groups and prices
AFTER = (0, 16)                                                        # bins summed for trips lost / gained: 0 to 240 min
PRE = (-8, -3)                                                         # the storm's own level: 120 to 30 min before
RATIOS = {"fare_trip": "fare per trip", "fare_mile": "fare per mile", "miles_trip": "miles per trip",
          "mins_trip": "minutes per trip", "mph": "speed (mph)", "shared": "pooled share"}


def pct(x):
    """Log effect to % change."""
    return 100 * np.expm1(x)


# --------------------------------------------------------------------------------------------------- event bins
def event_bins(P: pd.DataFrame, onsets: pd.DataFrame, ycols=None, keep=()) -> pd.DataFrame:
    """Per onset, bins j = -10..+20 around the onset bin, each y minus its mean over j in PRE (kept as pre_<y>).
    Columns in keep are carried along unchanged."""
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
            w[f"pre_{c}"] = pre[c].mean()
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


def summary(W: pd.DataFrame) -> pd.DataFrame:
    """Divvy and ride-hail effect per window, in %, with 95% CIs."""
    t = W.assign(effect=W.apply(lambda r: f"{r.pct:+.1f} [{r.lo:+.1f}, {r.hi:+.1f}]", axis=1), mode=W["mode"].map(MODES))
    return t.pivot(index="window", columns="mode", values="effect").reindex([w[0] for w in WINDOWS])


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


# --------------------------------------------------------------------------------------------------- plots
def plot_curves(curves: pd.DataFrame, ax=None, title="Trips around rain onsets"):
    """Mean Divvy and ride-hail curves (% vs a dry day) by minutes from onset, with 95% CI bands."""
    import matplotlib.pyplot as plt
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
    o = paths.out(1)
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


if __name__ == "__main__":
    main()
