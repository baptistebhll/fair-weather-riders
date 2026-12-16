"""One-minute rain gauges at Midway (MDW) and O'Hare (ORD) from the Iowa Environmental Mesonet, and the rain onsets of
RQ1. A minute is wet if precip > 0, or if the weather code reports rain while it is above 34 F; the city series is wet if
either gauge is (a storm often reaches one airport tens of minutes before the other). Onset (Apr-Oct, 06:00-20:59): the
first wet minute after >= 2 h dry (<= 20 missing minutes), with >= 0.02 in (0.5 mm) in the next hour.

    python -m src.data.rain.rain_1min pull MDW 2024 [3-11]    # one station-season, Mar-Nov
    python -m src.data.rain.rain_1min build                   # minute table, onsets.csv, iem_file_check.csv (~1 min)"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from src.utils import paths

RAW = paths.WEATHER_RAW / "iem_1min"
STATIONS = ("MDW", "ORD")
YEARS = (2023, 2024)
URL = ("https://mesonet.agron.iastate.edu/cgi-bin/request/asos1min.py?station={st}&vars=precip&vars=ptype"
       "&vars=tmpf&sts={a}&ets={b}&sample=1min&what=download&tz=UTC")


def _out() -> Path:
    return paths.out(paths.RAIN_RIDEHAIL)


def minutes_path() -> Path:
    """Path of the minute table."""
    return _out() / "raw" / "rain_1min.parquet"


def onsets_path() -> Path:
    """Path of onsets.csv."""
    return _out() / "onsets.csv"


# --------------------------------------------------------------------------------------------------- download
def pull(station: str, year: int, months=range(3, 12), tries: int = 3) -> None:
    """Download one station's monthly 1-minute files (resumable: existing files are kept)."""
    RAW.mkdir(parents=True, exist_ok=True)
    for m in months:
        # local month = UTC month shifted by 5-6 h; take a little extra on both sides
        a = pd.Timestamp(f"{year}-{m:02d}-01") + pd.Timedelta(hours=5)
        b = (a + pd.offsets.MonthBegin(1)).normalize() + pd.Timedelta(hours=6)
        f = RAW / f"{station}_{year}-{m:02d}.csv"
        if f.exists() and f.stat().st_size > 1000:
            continue
        url = URL.format(st=station, a=f"{a:%Y-%m-%dT%H:%MZ}", b=f"{b:%Y-%m-%dT%H:%MZ}")
        for k in range(tries):
            try:
                r = requests.get(url, timeout=600)
                if r.status_code == 200:
                    f.write_bytes(r.content)
                    print(station, year, m, len(r.content), flush=True)
                    break
            except requests.RequestException as e:  # noqa: PERF203
                print(station, year, m, repr(e)[:200], flush=True)
            time.sleep(10 * (k + 1))
        else:
            print("FAILED", station, year, m, flush=True)


# --------------------------------------------------------------------------------------------------- minute series
def read_station(station: str, years=YEARS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Minute series of one gauge on a full Mar-Nov minute index (local naive time) and a file-completeness table."""
    parts, checks = [], []
    for f in sorted(RAW.glob(f"{station}_*.csv")):
        ym = f.stem.split("_")[1]
        y, m = map(int, ym.split("-"))
        if y not in years:
            continue
        d = pd.read_csv(f, dtype=str)
        checks.append(dict(station=station, month=ym, rows=len(d),
                           share=len(d) / (pd.Period(ym, "M").days_in_month * 1440)))
        parts.append(d)
    d = pd.concat(parts)
    d["t"] = (pd.to_datetime(d["valid(UTC)"]).dt.tz_localize("UTC").dt.tz_convert("America/Chicago")
              .dt.tz_localize(None))
    d["precip_in"] = pd.to_numeric(d["precip"], errors="coerce")
    d["tmpf"] = pd.to_numeric(d["tmpf"], errors="coerce")
    # the repeated local hour of the autumn clock change: keep the first
    d = d.drop_duplicates("t").set_index("t").sort_index()
    full = pd.DatetimeIndex(np.concatenate([pd.date_range(f"{y}-03-01", f"{y}-11-30 23:59", freq="min").values
                                            for y in years]))
    d = d.reindex(full)
    pt = d["ptype"].fillna("M")
    liquid = pt.str.match(r"^(R|P|\?)") & (d["tmpf"] > 34)
    d["wet"] = ((d["precip_in"] > 0) | liquid).astype(float)
    d.loc[d["precip_in"].isna() & (pt == "M"), "wet"] = np.nan
    return d[["precip_in", "tmpf", "wet"]].rename_axis("t"), pd.DataFrame(checks)


def gauges(years=YEARS, stations=STATIONS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """City minute series: wet = max over gauges (NaN only if every gauge is missing), plus per-gauge columns."""
    cols, checks = {}, []
    for st in stations:
        s, c = read_station(st, years)
        cols[f"wet_{st.lower()}"] = s["wet"]
        cols[f"precip_{st.lower()}"] = s["precip_in"]
        checks.append(c)
    m = pd.DataFrame(cols)
    m["wet"] = np.fmax.reduce([m[f"wet_{st.lower()}"] for st in stations])
    m["precip_in"] = np.fmax.reduce([m[f"precip_{st.lower()}"] for st in stations])
    return m, pd.concat(checks, ignore_index=True)


# --------------------------------------------------------------------------------------------------- onsets
def onsets(m: pd.DataFrame) -> pd.DataFrame:
    """Onsets (t, acc60_in = inches in the next 60 min) from a minute frame with columns wet (0/1/NaN) and precip_in.
    Seasons are handled one calendar year at a time, so the gap between seasons never counts as a dry spell."""
    rows = []
    for _, mm in m.groupby(m.index.year):
        wet = mm["wet"].fillna(0).values
        p = mm["precip_in"].fillna(0).values
        miss = mm["wet"].isna().values
        t = mm.index
        wet_idx = np.flatnonzero(wet > 0)
        prev = np.r_[-10**9, wet_idx[:-1]]
        for i, j in zip(wet_idx, prev):
            if i - j < 120 or i < 120:
                continue
            ts = t[i]
            if not (4 <= ts.month <= 10 and 6 <= ts.hour < 21):
                continue
            acc = p[i:i + 60].sum()
            if acc < 0.02 or miss[i - 120:i].sum() > 20:
                continue
            rows.append(dict(t=ts, acc60_in=acc))
    return pd.DataFrame(rows).sort_values("t").reset_index(drop=True)


def ends(m: pd.DataFrame, min_len: int = 30, min_in: float = 0.02) -> pd.DataFrame:
    """Rain ends, the mirror of onsets: t is the first dry minute after a rain spell that is followed by >= 2 h dry
    (<= 20 missing minutes), Apr-Oct, 06:00-20:59. A spell is a run of wet minutes with gaps under 2 h; it must last
    >= min_len minutes and bring >= min_in inches. Columns: t, start (the spell's first wet minute), len_min, total_in and
    dry_after_min, the minutes until the next wet minute (capped at 600)."""
    rows = []
    for _, mm in m.groupby(m.index.year):
        wet = mm["wet"].fillna(0).values
        p = mm["precip_in"].fillna(0).values
        miss = mm["wet"].isna().values
        t = mm.index
        w = np.flatnonzero(wet > 0)
        if len(w) == 0:
            continue
        cut = np.flatnonzero(np.diff(w) >= 120)                  # last wet minute of each spell but the final one
        starts, lasts = w[np.r_[0, cut + 1]], w[np.r_[cut, len(w) - 1]]
        nxt = np.r_[starts[1:], len(t) + 600]
        for a, b, c in zip(starts, lasts, nxt):
            e = b + 1
            if e + 120 > len(t) or miss[e:e + 120].sum() > 20:
                continue
            te = t[e]
            if not (4 <= te.month <= 10 and 6 <= te.hour < 21):
                continue
            total = p[a:e].sum()
            if e - a < min_len or total < min_in:
                continue
            rows.append(dict(t=te, start=t[a], len_min=int(e - a), total_in=total, dry_after_min=int(min(c - e, 600))))
    return pd.DataFrame(rows).sort_values("t").reset_index(drop=True)


# --------------------------------------------------------------------------------------------------- build / load
def build(years=YEARS) -> pd.DataFrame:
    """Read both gauges, then write the minute table, the file check and the onsets."""
    m, chk = gauges(years)
    out = _out()
    (out / "raw").mkdir(parents=True, exist_ok=True)
    chk.to_csv(out / "iem_file_check.csv", index=False)
    short = chk[chk.share < 0.9]
    if len(short):
        print("gauge-months with < 90% of minutes (the other gauge fills in):\n", short.to_string(index=False))
    m.to_parquet(minutes_path())
    on = onsets(m)
    on.to_csv(onsets_path(), index=False)
    print(on.groupby(on.t.dt.year).size().to_string(), "\n", len(on), "onsets")
    return on


def load_minutes(columns=("wet", "precip_in")) -> pd.DataFrame:
    """Some columns of the minute table."""
    return pd.read_parquet(minutes_path(), columns=list(columns))


def load_onsets(years=None) -> pd.DataFrame:
    """The rain onsets, optionally of some years only."""
    on = pd.read_csv(onsets_path(), parse_dates=["t"])
    return on if years is None else on[on.t.dt.year.isin(years)].reset_index(drop=True)


if __name__ == "__main__":
    cmd, *args = sys.argv[1:] or ["build"]
    if cmd == "pull":
        st, y, *mm = args
        m0, m1 = map(int, (mm[0] if mm else "3-11").split("-"))
        pull(st, int(y), range(m0, m1 + 1))
    else:
        build()
