"""RQ1, rain: Divvy and ride-hail trips around rain onsets. The design is in results.ipynb, 7.1.

An event study on the 1-minute rain onsets (src/data/rain/rain_1min.py) in 15-min bins, because the portal rounds ride-hail
start times to the nearest 15 min. A bin is "clean" if no gauge is wet within +-3 h.

Run from the repository root:  python -m src.models.rq1_rain        (~10 s once the onsets exist; data/processed/rq1_rain/)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.divvy import load
from src.data.panels import storms
from src.data.panels.storms import MODES
from src.data.rain import rain_1min
from src.data.ridehail import portal_tnp
from src.utils import paths

YEARS = rain_1min.YEARS
WINDOWS = [("-120 to -30", -8, -2), ("-30 to 0", -2, 0), ("0 to 15", 0, 1), ("15 to 30", 1, 2), ("30 to 60", 2, 4),
           ("60 to 120", 4, 8), ("120 to 240", 8, 16)]               # (minutes, lo, hi) in 15-min bins, lo <= j < hi


def pct(x):
    """Log effect to % change."""
    return 100 * np.expm1(x)


def event_bins(P: pd.DataFrame, onsets: pd.DataFrame) -> pd.DataFrame:
    """Per onset, bins j = -10..+20 around the onset bin, y minus its mean over j in [-8, -3]."""
    rows = []
    for t in onsets.t:
        t0 = t.round("15min")
        if t0 not in P.index:
            continue
        w = P.loc[t0 - pd.Timedelta("150min"): t0 + pd.Timedelta("300min"), [f"y_{m}" for m in MODES]].copy()
        w["j"] = ((w.index - t0) / pd.Timedelta("15min")).astype(int)
        pre = w[(w.j >= -8) & (w.j <= -3)]
        for m in MODES:
            w[f"y_{m}"] -= pre[f"y_{m}"].mean()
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


def effects(B: pd.DataFrame, windows, rng) -> pd.DataFrame:
    """Per mode and window (label, lo, hi): mean over onsets of the mean y over lo <= j < hi, in %, with a 95% CI."""
    rows = []
    for m in [m for m in MODES if B[f"y_{m}"].notna().any()]:
        for lab, lo, hi in windows:
            E = B[(B.j >= lo) & (B.j < hi)].groupby(["event", "date"])[f"y_{m}"].mean().reset_index().dropna()
            mu, a, b = boot_dates(E, f"y_{m}", rng)
            rows.append(dict(mode=m, window=lab, pct=pct(mu), lo=pct(a), hi=pct(b), onsets=len(E)))
    return pd.DataFrame(rows)


def summary(W: pd.DataFrame) -> pd.DataFrame:
    """Divvy and ride-hail effect per window, in %, with 95% CIs."""
    t = W.assign(effect=W.apply(lambda r: f"{r.pct:+.1f} [{r.lo:+.1f}, {r.hi:+.1f}]", axis=1), mode=W["mode"].map(MODES))
    return t.pivot(index="window", columns="mode", values="effect").reindex([w[0] for w in WINDOWS])


def plot_curves(curves: pd.DataFrame):
    """Mean Divvy and ride-hail curves (% vs a dry day) by minutes from onset, with 95% CI bands."""
    import matplotlib.pyplot as plt
    from src.utils.plots import DIVVY, PAL, RIDEHAIL
    ax = plt.subplots(figsize=(8, 4))[1]
    for m, col in [("divvy", DIVVY), ("rh", RIDEHAIL)]:
        c = curves[curves["mode"] == m].sort_values("min")
        if c.empty:
            continue
        ax.plot(c["min"], c.pct, color=col, lw=2, marker="o", ms=3, label=MODES[m])
        ax.fill_between(c["min"], c.lo, c.hi, color=col, alpha=0.18, lw=0)
    ax.axvline(0, color=PAL["ink"], lw=0.8, ls=":")
    ax.axhline(0, color=PAL["ink3"], lw=0.8)
    ax.set(xlim=(-150, 300), xlabel="minutes from the first rain (15-min bin centres)", ylabel="% vs a dry day",
           title="Trips around rain onsets")
    ax.legend(loc="lower left")
    return ax


def main():
    """Run the event study and write its tables."""
    o = paths.out(1)
    if not rain_1min.onsets_path().exists():
        rain_1min.build()
    wet = rain_1min.load_minutes(["wet"]).wet
    bikes = storms.divvy_counts(load.con(memory_limit="4GB", threads=3, fresh=True), YEARS)
    P = storms.panel(portal_tnp.load_city15(), bikes, wet)
    on = rain_1min.load_onsets(YEARS)
    B = event_bins(P, on[on.t.dt.normalize().isin(set(P.day))])
    rng = np.random.default_rng(11)
    W = effects(B, WINDOWS, rng)
    W.to_csv(o / "windows.csv", index=False)
    C = effects(B, [(j, j, j + 1) for j in sorted(B.j.unique())], rng)
    C.assign(min=15 * C.window).to_csv(o / "curves.csv", index=False)
    print(summary(W).to_string())


if __name__ == "__main__":
    main()
