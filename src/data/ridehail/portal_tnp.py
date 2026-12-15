"""City-wide ride-hail (TNP) trips per 15 minutes from the Chicago Data Portal (`n26f-ihde`, 2023-24), counted by the
portal (one query per month, about 1 min each). Start times are "rounded to the nearest 15 minutes": a trip labelled t
started in [t - 7.5, t + 7.5) min.

    python -m src.data.ridehail.portal_tnp tnp15 n26f-ihde 2024 4-6      # resumable, one file per month in data/raw/portal/
    python -m src.data.ridehail.portal_tnp links [city15|dist15]         # or, when the API times out: one link per week
    python -m src.data.ridehail.portal_tnp import [city15|dist15]        # to save by hand in data/raw/portal/<folder>_csv/
city15 counts trips per 15 min and pooled flag; dist15 per 15 min and distance band, with tips."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path


import pandas as pd
import requests

from src.utils import paths

DOMAIN = "data.cityofchicago.org"
RAW = paths.PORTAL_RAW

_http = requests.Session()
_http.headers.update({"User-Agent": "fair-weather-riders (EPFL CS-401 student project)"})
if os.environ.get("SOCRATA_APP_TOKEN"):
    _http.headers["X-App-Token"] = os.environ["SOCRATA_APP_TOKEN"]


# --------------------------------------------------------------------------------------------------- Socrata client
def get(dataset: str, params: dict, timeout: int = 600, tries: int = 4, wait: int = 20) -> list[dict]:
    """One SoQL request with retries (timeouts, 408/429/5xx). Query errors (400/403/404) are raised at once."""
    url = f"https://{DOMAIN}/resource/{dataset}.json"
    last = None
    for k in range(tries):
        try:
            r = _http.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code}: {r.text[:300]}"
            if r.status_code in (400, 403, 404):
                break
        except requests.RequestException as e:  # noqa: PERF203
            last = repr(e)
        print(f"retry {dataset} {k}: {last}"[:300], flush=True)
        time.sleep(wait * (k + 1))
    raise RuntimeError(f"Socrata request failed: {dataset} {params} -> {last}")


def query(dataset: str, select: str, where: str | None = None, group: str | None = None, page_size: int = 50_000,
          timeout: int = 600) -> pd.DataFrame:
    """SoQL query with paging ($limit/$offset), ordered by the group keys so pages are stable. Values stay strings."""
    base = {"$select": select, "$where": where, "$group": group, "$order": group or ":id"}
    base = {k: v for k, v in base.items() if v}
    rows, offset = [], 0
    while True:
        page = get(dataset, dict(base, **{"$limit": page_size, "$offset": offset}), timeout=timeout)
        rows += page
        offset += len(page)
        if len(page) < page_size:
            return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------------- pull
CITY15_SELECT = ("trip_start_timestamp, shared_trip_authorized, count(*) as n, count(fare) as n_fare, "
                 "sum(fare) as s_fare, sum(trip_miles) as s_miles, sum(trip_seconds) as s_secs, "
                 "count(trip_miles) as n_miles, count(trip_seconds) as n_secs")
CITY15_GROUP = "trip_start_timestamp, shared_trip_authorized"


def pull_city15_month(dataset: str, year: int, month: int) -> None:
    """City-wide ride-hail per 15-min bin x pooled flag for one calendar month."""
    out = RAW / "tnp15"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{dataset}_{year}-{month:02d}.parquet"
    if f.exists():
        return
    t0 = time.time()
    a, b = pd.Timestamp(year, month, 1), pd.Timestamp(year, month, 1) + pd.offsets.MonthBegin(1)
    where = f"trip_start_timestamp >= '{a:%Y-%m-%dT%H:%M:%S}' AND trip_start_timestamp < '{b:%Y-%m-%dT%H:%M:%S}'"
    try:
        df = query(dataset, CITY15_SELECT, where=where, group=CITY15_GROUP, timeout=1500)
    except RuntimeError as e:
        print(f"FAILED {dataset} {year}-{month:02d}: {e}"[:300], flush=True)
        return
    for c in df.columns:
        if c not in ("trip_start_timestamp", "shared_trip_authorized"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["t"] = pd.to_datetime(df.pop("trip_start_timestamp"))
    df["shared_trip_authorized"] = df["shared_trip_authorized"].astype(str)
    df.to_parquet(f, index=False)
    print(f"{dataset} {year}-{month:02d} rows={len(df)} trips={int(df.n.sum())} {time.time() - t0:.0f}s", flush=True)



DIST15_SELECT = ("trip_start_timestamp, case(trip_miles < 1, '0-1', trip_miles < 2, '1-2', trip_miles < 5, '2-5', "
                 "trip_miles >= 5, '5+') as dist, count(*) as n, count(fare) as n_fare, sum(fare) as s_fare, "
                 "count(tip) as n_tip, sum(tip) as s_tip, sum(case(tip > 0, 1, tip <= 0, 0)) as n_tipped, "
                 "sum(trip_miles) as s_miles, sum(trip_seconds) as s_secs, count(trip_seconds) as n_secs")
DIST15_GROUP = "trip_start_timestamp, dist"
# name -> (select, group, key column besides the time, folder of the monthly files)
QUERIES = {"city15": (CITY15_SELECT, CITY15_GROUP, "shared_trip_authorized", "tnp15"),
           "dist15": (DIST15_SELECT, DIST15_GROUP, "dist", "tnp15_dist")}


def week_links(name: str = "city15", dataset: str = "n26f-ihde", years=(2023, 2024), months=(4, 10)) -> Path:
    """Write <folder>_csv/links.html: one CSV link per week of the given months for one query of QUERIES, to download by
    hand in a browser when the API times out on whole months."""
    from urllib.parse import quote, urlencode
    select, group, _, folder = QUERIES[name]
    items = []
    for y in years:
        a, end = pd.Timestamp(y, months[0], 1), pd.Timestamp(y, months[1], 1) + pd.offsets.MonthBegin(1)
        while a < end:
            b = min(a + pd.Timedelta(days=7), end)
            q = {"$select": select, "$group": group, "$limit": 50_000,
                 "$where": f"trip_start_timestamp >= '{a:%Y-%m-%dT%H:%M:%S}' AND trip_start_timestamp < '{b:%Y-%m-%dT%H:%M:%S}'"}
            url = f"https://{DOMAIN}/resource/{dataset}.csv?" + urlencode(q, quote_via=quote)
            items.append(f"<li><a href='{url}'>{a:%Y-%m-%d} to {b - pd.Timedelta(days=1):%Y-%m-%d}</a></li>")
            a = b
    f = RAW / f"{folder}_csv" / "links.html"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("<!DOCTYPE html><meta charset='utf-8'><title>Ride-hail weeks</title><style>a:visited{color:#999}</style>"
                 f"<p>Save every CSV in this folder, then run <code>python -m src.data.ridehail.portal_tnp import {name}"
                 f"</code>.</p><ol>{''.join(items)}</ol>", encoding="utf-8")
    print(f"{len(items)} links in {f}")
    return f


def import_csv(name: str = "city15", dataset: str = "n26f-ihde") -> pd.Series:
    """Turn CSVs of one query of QUERIES, downloaded by hand from the portal (any name, any period, overlaps allowed),
    into monthly parquet files. Returns the number of 15-min bins per day, to spot missing weeks."""
    _, _, key, folder = QUERIES[name]
    src = RAW / f"{folder}_csv"
    fs = sorted(src.glob("*.csv"))
    if not fs:
        raise SystemExit(f"no CSV in {src}")
    x = pd.concat([pd.read_csv(f, dtype={key: str}) for f in fs], ignore_index=True)
    x["t"] = pd.to_datetime(x.pop("trip_start_timestamp"))
    if key == "shared_trip_authorized":
        x[key] = x[key].str.capitalize()                                  # same text as the JSON pull
    x = x.drop_duplicates(["t", key]).sort_values("t")
    out = RAW / folder
    out.mkdir(parents=True, exist_ok=True)
    for (y, m), g in x.groupby([x.t.dt.year, x.t.dt.month]):
        g.to_parquet(out / f"{dataset}_{y}-{m:02d}.parquet", index=False)
    bins = x.groupby(x.t.dt.normalize()).t.nunique()
    print(f"{len(fs)} CSV, {len(x)} rows, {int(x.n.sum()):,} trips, {len(bins)} days")
    return bins


# --------------------------------------------------------------------------------------------------- loader
def load_city15(months=range(3, 12)) -> pd.Series:
    """City-wide ride-hail trips (pooled or not) per 15-min bin, for the bins in the pulled months (empty if none)."""
    fs = sorted((RAW / "tnp15").glob("*.parquet"))
    if not fs:
        return pd.Series(dtype=float, name="rh")
    x = pd.concat([pd.read_parquet(f, columns=["t", "shared_trip_authorized", "n"]) for f in fs])
    x = x.drop_duplicates(["t", "shared_trip_authorized"])
    x = x[x.t.dt.month.isin(list(months))]
    return x.groupby("t").n.sum().rename("rh")


def load_dist15(months=range(3, 12)) -> pd.DataFrame:
    """Ride-hail sums per 15-min bin and distance band (dist: 0-1, 1-2, 2-5, 5+ miles): trips, fare, tip, tipped
    trips, miles and seconds, with the number of trips that report each. Tips are rounded to $1 by the portal."""
    fs = sorted((RAW / "tnp15_dist").glob("*.parquet"))
    if not fs:
        return pd.DataFrame()
    x = pd.concat([pd.read_parquet(f) for f in fs]).drop_duplicates(["t", "dist"])
    return x[x.t.dt.month.isin(list(months)) & x.dist.notna()].reset_index(drop=True)


SUMS = ["n", "n_shared", "n_fare", "s_fare", "n_miles", "s_miles", "n_secs", "s_secs"]


def load_city15_full(months=range(3, 12)) -> pd.DataFrame:
    """City-wide ride-hail sums per 15-min bin: trips, pooled trips (n_shared), and fare, miles and seconds with the
    number of trips that report each. Fares are rounded to $2.50 by the portal and exclude tips."""
    fs = sorted((RAW / "tnp15").glob("*.parquet"))
    if not fs:
        return pd.DataFrame(columns=SUMS, dtype=float)
    x = pd.concat([pd.read_parquet(f) for f in fs]).drop_duplicates(["t", "shared_trip_authorized"])
    x = x[x.t.dt.month.isin(list(months))]
    x["n_shared"] = x.n.where(x.shared_trip_authorized.str.lower() == "true", 0)
    return x.groupby("t")[SUMS].sum()


if __name__ == "__main__":
    cmd, *a = sys.argv[1:] or ["help"]
    if cmd == "tnp15":
        ds, y, mm = a
        m0, m1 = map(int, mm.split("-"))
        for m in range(m0, m1 + 1):
            pull_city15_month(ds, int(y), m)
    elif cmd == "links":
        week_links(*a)
    elif cmd == "import":
        b = import_csv(*a)
        for (y, m), g in b.groupby([b.index.year, b.index.month]):
            print(f"{y}-{m:02d}: {len(g)} days, {int((g < 96).sum())} with fewer than 96 bins")
    else:
        raise SystemExit(__doc__)
