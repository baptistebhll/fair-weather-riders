"""RQ1, rain: Divvy and ride-hail trips around rain onsets. The design and its formulas are in results.ipynb, 7.1.

Two event studies on the 1-minute rain onsets (src/data/rain_1min.py): Divvy alone (228 onsets, 5-min bins) and Divvy
vs city-wide ride-hail (42 onsets, 15-min bins, because the portal rounds start times to the nearest 15 min). A bin is
"clean" if no gauge is wet within +-3 h. The placebo uses dry days one week before and after each onset.

Run from the repository root:  python -m src.models.rq1_rain        (~10 s once the onsets exist; data/processed/rq1_rain/)
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from src.data import divvy, portal_tnp, rain_1min
from src.utils import paths

HOL = USFederalHolidayCalendar().holidays("2013-01-01", "2025-12-31")
YEARS_A = (2014, 2015, 2016, 2017, 2018, 2019, 2021, 2022)      # Divvy-only event study (2020 left out)
YEARS_B = (2019, 2021, 2022, 2023, 2024)                         # years with some ride-hail counts
BIKES = "(rideable_type IS NULL OR rideable_type IN ('classic_bike', 'docked_bike', 'electric_bike'))"
PLACEBO = "placebo (dry, +-7 d)"


def out() -> Path:
    """Output folder of RQ1."""
    return paths.out(1)


def pct(x):
    """Log effect to % change."""
    return 100 * np.expm1(x)


# ------------------------------------------------------------------------------------------------- shared helpers
def daytype(t) -> np.ndarray:
    """'we' for weekends and US federal holidays, 'wd' for other days."""
    t = pd.DatetimeIndex(t)
    return np.where((t.dayofweek >= 5) | t.normalize().isin(HOL), "we", "wd")


def clean_mask(wet: pd.Series, idx, freq: str) -> np.ndarray:
    """True for bins with no wet minute (either gauge) within +-3 h. Missing minutes count as dry."""
    near = wet.fillna(0).rolling("361min", center=True).max()
    near.index = near.index.floor(freq)
    near = near.groupby(level=0).max()
    return near.reindex(pd.DatetimeIndex(idx).floor(freq)).values == 0


def add_expected(P: pd.DataFrame, cols, wet: pd.Series, freq: str) -> pd.DataFrame:
    """Add clean, e_<col> (mean over clean bins of the same year, month, day type, clock) and y_<col>."""
    P["day"] = P.index.normalize()
    P["clock"] = P.index - P.day
    P["year"], P["month"] = P.index.year, P.index.month
    P["dt"] = daytype(P.index)
    P["clean"] = clean_mask(wet, P.index, freq)
    keys = ["year", "month", "dt", "clock"]
    for c in cols:
        e = P[P.clean].groupby(keys)[c].mean().rename("e")
        P[f"e_{c}"] = P.join(e, on=keys)["e"]
        P[f"y_{c}"] = np.log(P[c] + 1) - np.log(P[f"e_{c}"] + 1)
    return P


def day_bins(days, freq: str) -> pd.DatetimeIndex:
    """Every bin of the given days at frequency freq."""
    step = pd.Timedelta(freq)
    return pd.DatetimeIndex(np.concatenate([pd.date_range(d, d + pd.Timedelta("1D") - step, freq=freq).values
                                            for d in days]))


def boot_dates(E: pd.DataFrame, col: str, rng, n: int = 2000):
    """E: one row per onset with columns date and col. Mean over onsets and a percentile CI from resampling DATES.
    Returns (mean, lo, hi, n_onsets)."""
    g = E.dropna(subset=[col]).groupby("date")[col].agg(["sum", "size"])
    if len(g) < 3:
        return np.nan, np.nan, np.nan, int(g["size"].sum())
    s, c = g["sum"].values, g["size"].values
    idx = rng.integers(0, len(g), (n, len(g)))
    bs = s[idx].sum(1) / c[idx].sum(1)
    return s.sum() / c.sum(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), int(c.sum())


def effects(P: pd.DataFrame, col: str, windows, rng, t: str = "k") -> pd.DataFrame:
    """Per window (label, lo, hi): mean over onsets of each onset's mean `col` over lo <= t < hi, in %, with a 95% CI
    from resampling onset dates."""
    rows = []
    for lab, lo, hi in windows:
        E = P[(P[t] >= lo) & (P[t] < hi)].groupby(["event", "date"])[col].mean().reset_index()
        mu, a, b, n = boot_dates(E, col, rng)
        rows.append(dict(window=lab, pct=pct(mu), lo=pct(a), hi=pct(b), n_events=n, n_dates=E.dropna().date.nunique()))
    return pd.DataFrame(rows)


def divvy_counts(c, years, minutes: int, nearest: bool) -> pd.Series:
    """City-wide Divvy bike starts per bin, Mar-Nov. nearest=True labels bin t = [t - w/2, t + w/2) (the ride-hail
    convention); False labels it [t, t + w). Scooters are left out."""
    shift = f" + INTERVAL {minutes * 30} SECOND" if nearest else ""
    d = c.sql(f"""
        SELECT time_bucket(INTERVAL {minutes} MINUTE, started_at{shift}) AS t, count(*) AS n
        FROM trips WHERE year IN ({",".join(map(str, years))}) AND month BETWEEN 3 AND 11 AND {BIKES}
        GROUP BY t ORDER BY t""").df()
    return d.set_index("t").n


# ------------------------------------------------------------------------------------------------- Divvy only, 5 min
WINDOWS_A = [(-60, -30), (-30, 0), (0, 15), (15, 30), (30, 60), (60, 120), (120, 240)]


def frame5(counts: pd.Series, wet: pd.Series) -> pd.DataFrame:
    """5-min Divvy frame on every day with trips: n, clean, e_n, y_n."""
    days = sorted(counts.index.normalize().unique())
    idx = day_bins(days, "5min")
    return add_expected(counts.reindex(idx, fill_value=0).to_frame("n"), ["n"], wet, "5min")


def event_offsets(f: pd.DataFrame, on: pd.DataFrame, step: int = 5) -> pd.DataFrame:
    """Per onset, bins from -150 to +300 min: k = bin centre - onset minute, yn = y - pre-window mean."""
    per = []
    for t in on.t:
        pre = f.loc[t - pd.Timedelta("120min"): t - pd.Timedelta("31min"), "y_n"].dropna()
        w = f.loc[t - pd.Timedelta("150min"): t + pd.Timedelta("300min"), ["y_n"]].dropna()
        if len(pre) == 0 or len(w) == 0:
            continue
        w["k"] = (w.index + pd.Timedelta(minutes=step / 2) - t) / pd.Timedelta("1min")
        w["yn"] = w.y_n - pre.mean()
        w["event"], w["date"] = t, t.normalize()
        per.append(w[["k", "yn", "event", "date"]])
    return pd.concat(per, ignore_index=True)


def windows_a(P: pd.DataFrame, rng) -> pd.DataFrame:
    """Divvy-only effect in each window of WINDOWS_A (5-min design, 95% CI from onset dates)."""
    return effects(P, "yn", [(f"[{a},{b})", a, b) for a, b in WINDOWS_A], rng)


def storm_stats(P: pd.DataFrame, a: float = 60, b: float = 120) -> pd.DataFrame:
    """Spread across storms of the per-onset effect in [a, b) min. An onset without a dry baseline there drops out."""
    per = P[(P.k >= a) & (P.k < b)].groupby("event").yn.mean()
    v = pct(per)
    return pd.DataFrame([dict(window=f"[{a},{b})", n_onsets=len(v), mean_of_logs_pct=pct(per.mean()),
                              median_pct=v.median(), share_below_0=(v < 0).mean(),
                              share_below_minus_third=(v < -100 / 3).mean(),
                              q25_pct=v.quantile(0.25), q75_pct=v.quantile(0.75))])


# ------------------------------------------------------------------------------------------------- Divvy vs ride-hail
MODES = ["divvy", "rh"]
WINDOWS_B = [("[-120,-30)", -8, -2), ("[-30,0)", -2, 0), ("onset bin", 0, 1), ("+15", 1, 2), ("+30-45", 2, 4),
             ("+60-105", 4, 8), ("+120-225", 8, 16)]                    # (label, lo, hi) in 15-min steps, lo <= j < hi


def panel15(rh: pd.Series, divvy15: pd.Series, wet: pd.Series) -> pd.DataFrame:
    """15-min panel on every day with ride-hail counts. has_rh marks bins present in the ride-hail pull."""
    idx = day_bins(sorted(set(rh.index.normalize())), "15min")
    P = pd.DataFrame({"divvy": divvy15.reindex(idx, fill_value=0), "rh": rh.reindex(idx)}, index=idx)
    P["has_rh"] = P.rh.notna()
    P["rh"] = P.rh.fillna(0)
    return add_expected(P, MODES, wet, "15min")


def event_bins15(P: pd.DataFrame, on: pd.DataFrame) -> pd.DataFrame:
    """Per onset, bins j = -10..+20 around the onset bin, y normalised by its j in [-8, -3] mean."""
    rows = []
    for t in on.t:
        t0 = t.round("15min")
        if t0 not in P.index:
            continue
        w = P.loc[t0 - pd.Timedelta("150min"): t0 + pd.Timedelta("300min"),
                  [f"y_{m}" for m in MODES] + [f"e_{m}" for m in MODES]].copy()
        w["j"] = ((w.index - t0) / pd.Timedelta("15min")).astype(int)
        pre = w[(w.j >= -8) & (w.j <= -3)]
        for m in MODES:
            w[f"y_{m}"] -= pre[f"y_{m}"].mean()
        w["event"], w["date"] = t, t.normalize()
        rows.append(w.reset_index(drop=True))
    return pd.concat(rows, ignore_index=True)


def placebo_onsets(on: pd.DataFrame, P: pd.DataFrame, wet: pd.Series) -> pd.DataFrame:
    """Same clock time 7 days before and after each onset, kept if no wet minute in [-150, +300] min and every
    ride-hail bin of the window was pulled."""
    pl = pd.concat([on.assign(t=on.t - pd.Timedelta("7D")), on.assign(t=on.t + pd.Timedelta("7D"))])
    keep = []
    for t in pl.t:
        w = P.loc[t.round("15min") - pd.Timedelta("150min"): t.round("15min") + pd.Timedelta("300min")]
        r = wet.loc[t - pd.Timedelta("150min"): t + pd.Timedelta("300min")]
        keep.append(len(w) == 31 and w.has_rh.all() and len(r) > 0 and r.fillna(0).max() == 0)
    return pl[keep].reset_index(drop=True)


def windows15(groups: dict, rng) -> pd.DataFrame:
    """Divvy and ride-hail effects in each window of WINDOWS_B, for each group of onsets (rain, placebo)."""
    return pd.concat([effects(sel, f"y_{m}", WINDOWS_B, rng, "j").assign(group=grp, outcome=m)
                      for grp, sel in groups.items() for m in MODES], ignore_index=True)


def curves15(B: pd.DataFrame, rng) -> pd.DataFrame:
    """Divvy and ride-hail effects in every 15-min bin from -150 to +300 min (the curves of the figure)."""
    js = sorted(B.j.unique())
    C = pd.concat([effects(B, f"y_{m}", [(j, j, j + 1) for j in js], rng, "j").assign(outcome=m) for m in MODES],
                  ignore_index=True).rename(columns={"window": "j"})
    return C.assign(min=15 * C.j)


def ledger15(B: pd.DataFrame, W: pd.DataFrame) -> pd.DataFrame:
    """Trips per 15 min lost (Divvy) and gained (ride-hail) per window, from expected levels x window effects."""
    rows = []
    for lab, a, b in WINDOWS_B:
        g = B[(B.j >= a) & (B.j < b)]
        r = {"window": lab}
        for m in MODES:
            w = W[(W.group == "all") & (W.outcome == m) & (W.window == lab)].iloc[0]
            r[f"{m}_exp_per_15min"] = g[f"e_{m}"].mean()
            for k in ["pct", "lo", "hi"]:
                r[f"{m}_delta_{k}"] = g[f"e_{m}"].mean() * w[k] / 100
        r["rh_gain_per_divvy_loss"] = -r["rh_delta_pct"] / r["divvy_delta_pct"] if r["divvy_delta_pct"] < 0 else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------- rounding check
def rounding_table(probes: list[pd.DataFrame]) -> pd.DataFrame:
    """First bin of each ride-hail table vs the next one: about 0.5 if labels are nearest-rounded, about 1 if
    floored."""
    rows = []
    for p in probes:
        p = p.sort_values("t")
        rows.append(dict(dataset=p.dataset.iloc[0], first_bin=p.t.iloc[0], n_first=int(p.n.iloc[0]),
                         n_second=int(p.n.iloc[1]), ratio=p.n.iloc[0] / p.n.iloc[1]))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------- notebook
def summary(o: Path | None = None) -> pd.DataFrame:
    """The headline numbers in one small table, read from the outputs."""
    o = o or out()
    fmt = lambda r: f"{r.pct:+.1f} [{r.lo:+.1f}, {r.hi:+.1f}]"  # noqa: E731
    wa = pd.read_csv(o / "es_divvy_windows.csv").set_index("window").loc["[60,120)"]
    st = pd.read_csv(o / "es_divvy_storm_stats.csv").iloc[0]
    W = pd.read_csv(o / "es15_windows.csv").set_index(["group", "outcome", "window"])
    led = pd.read_csv(o / "es15_ledger.csv").set_index("window").loc["+60-105"]
    rows = [("Divvy, 60-120 min after onset (%)", fmt(wa), int(wa.n_events)),
            ("  median storm (%)", f"{st.median_pct:+.1f}", int(st.n_onsets)),
            ("  share of storms below normal", f"{st.share_below_0:.0%}", int(st.n_onsets)),
            ("  share down by more than a third", f"{st.share_below_minus_third:.0%}", int(st.n_onsets))]
    for grp, lab in [("all", "rain onsets"), (PLACEBO, "dry placebo")]:
        for m, name in [("divvy", "Divvy"), ("rh", "ride-hail")]:
            r = W.loc[(grp, m, "+60-105")]
            rows.append((f"{name}, +60-105 min, {lab} (%)", fmt(r), int(r.n_events)))
    rows.append(("ride-hail trips gained per Divvy trip lost, +60-105 min", f"{led.rh_gain_per_divvy_loss:.1f}",
                 int(W.loc[("all", "rh", "+60-105")].n_events)))
    return pd.DataFrame(rows, columns=["quantity", "estimate [95% CI]", "onsets"])


def plot_storms(bins_a: pd.DataFrame, ax=None, width: int = 30):
    """Every Divvy onset as a faint line (30-min bins), with the median and the middle half of storms."""
    import matplotlib.pyplot as plt
    from src.utils.plots import DIVVY, PAL
    b = bins_a.assign(t=np.floor(bins_a.k / width) * width)
    d = b.groupby(["event", "t"]).yn.mean().unstack()
    d = d.loc[:, (d.columns >= -120) & (d.columns < 240)]
    ax = ax or plt.subplots(figsize=(7, 4))[1]
    x = d.columns + width / 2
    for _, row in d.iterrows():
        ax.plot(x, pct(row.values), color=DIVVY, lw=0.6, alpha=0.12)
    q = d.quantile([0.25, 0.5, 0.75])
    ax.fill_between(x, pct(q.loc[0.25].values), pct(q.loc[0.75].values), color=DIVVY, alpha=0.25, lw=0)
    ax.plot(x, pct(q.loc[0.5].values), color=DIVVY, lw=2.5, label="median storm")
    ax.axvline(0, color=PAL["ink"], lw=0.8, ls=":")
    ax.axhline(0, color=PAL["ink3"], lw=0.8)
    ax.set(xlim=(-120, 240), ylim=(-100, 100), xlabel="minutes from the first rain",
           ylabel="Divvy trips, % vs a dry day", title=f"Divvy trips around {len(d)} rain onsets, one line per onset")
    ax.legend(loc="lower left")
    return ax


def plot_curves(curves: pd.DataFrame, ax=None):
    """Mean Divvy and ride-hail curves (% vs a dry day) by minutes from onset, with 95% CI bands."""
    import matplotlib.pyplot as plt
    from src.utils.plots import DIVVY, PAL, RIDEHAIL
    ax = ax or plt.subplots(figsize=(7, 4))[1]
    n = int(curves.n_events.max())
    for m, col, lab in [("divvy", DIVVY, "Divvy trip starts"), ("rh", RIDEHAIL, "ride-hail pickups")]:
        c = curves[curves.outcome == m].sort_values("min")
        ax.plot(c["min"], c.pct, color=col, lw=2, marker="o", ms=3, label=lab)
        ax.fill_between(c["min"], c.lo, c.hi, color=col, alpha=0.18, lw=0)
    ax.axvline(0, color=PAL["ink"], lw=0.8, ls=":")
    ax.axhline(0, color=PAL["ink3"], lw=0.8)
    ax.set(xlim=(-150, 300), xlabel="minutes from the first rain (15-min bin centres)", ylabel="% vs a dry day",
           title=f"Divvy and ride-hail trips around {n} rain onsets")
    ax.legend(loc="lower left")
    return ax


# ------------------------------------------------------------------------------------------------- run
def load_wet() -> pd.Series:
    """City wet-minute series (builds the minute table and the onsets first if they are missing)."""
    if not rain_1min.onsets_path().exists():
        rain_1min.build()
    return rain_1min.load_minutes(["wet"]).wet


def divvy_only(c, wet, o):
    """Run the 5-min Divvy-only design on the onsets of YEARS_A and write its tables."""
    rng = np.random.default_rng(7)
    on = rain_1min.load_onsets(YEARS_A)
    f = frame5(divvy_counts(c, YEARS_A, 5, nearest=False), wet)
    P = event_offsets(f, on[on.t.dt.normalize().isin(set(f.day))])
    P.to_parquet(o / "es_divvy_bins.parquet", index=False)
    windows_a(P, rng).to_csv(o / "es_divvy_windows.csv", index=False)
    storm_stats(P).to_csv(o / "es_divvy_storm_stats.csv", index=False)
    print(f"Divvy only: {P.event.nunique()} onsets")


def divvy_vs_ridehail(c, wet, o):
    """Run the 15-min Divvy vs ride-hail design and its dry placebo, and write its tables."""
    rng = np.random.default_rng(11)
    P = panel15(portal_tnp.load_city15(), divvy_counts(c, YEARS_B, 15, nearest=True), wet)
    on = rain_1min.load_onsets(YEARS_B)
    on = on[on.t.dt.normalize().isin(set(P.day))].reset_index(drop=True)
    B = event_bins15(P, on)
    pl = placebo_onsets(on, P, wet)
    print(f"Divvy vs ride-hail: {B.event.nunique()} onsets, {len(pl)} dry placebo onsets")
    W = windows15({"all": B, PLACEBO: event_bins15(P, pl)}, rng)
    W.to_csv(o / "es15_windows.csv", index=False)
    curves15(B, rng).to_csv(o / "es15_curves.csv", index=False)
    ledger15(B, W).to_csv(o / "es15_ledger.csv", index=False)


def main():
    """Build the onsets if needed, run both designs and the rounding check, and print the summary."""
    t0 = time.time()
    o = out()
    wet = load_wet()
    c = divvy.con(memory_limit="4GB", threads=3, fresh=True)
    divvy_only(c, wet, o)
    divvy_vs_ridehail(c, wet, o)
    probes = [portal_tnp.rounding_probe(ds) for ds in (portal_tnp.TNP_2018_22, portal_tnp.TNP_2023_24)]
    rounding_table(probes).to_csv(o / "rounding_check.csv", index=False)
    pd.set_option("display.width", 160)
    print(summary(o).to_string(index=False))
    print(pd.read_csv(o / "rounding_check.csv").round({"ratio": 2}).to_string(index=False))
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
