"""City-wide ride-hail (TNP) trips per 15 minutes from the Chicago Data Portal (`m6dm-c72p` 2018-11 to 2022, `n26f-ihde`
2023-24), counted by the portal (one query per month, 3-10 min each). Start times are "rounded to the nearest 15
minutes": a trip labelled t started in [t - 7.5, t + 7.5) min, which `rounding_probe` checks.

    python -m src.data.portal_tnp tnp15 m6dm-c72p 2022 5-10     # resumable, one file per month in data/raw/portal/
    python -m src.data.portal_tnp rounding"""
from __future__ import annotations

import os
import sys
import time


import pandas as pd
import requests

from src.utils import paths

DOMAIN = "data.cityofchicago.org"
TNP_2018_22 = "m6dm-c72p"
TNP_2023_24 = "n26f-ihde"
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
    where = f"date_extract_y(trip_start_timestamp)={year} AND date_extract_m(trip_start_timestamp)={month}"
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



def rounding_probe(dataset: str) -> pd.DataFrame:
    """Trips in the first ten 15-min bins of a table (t, n, dataset). Cached as CSV after the first call."""
    out = RAW / "rounding"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{dataset}_first_bins.csv"
    if f.exists():
        return pd.read_csv(f, parse_dates=["t"])
    df = pd.DataFrame(get(dataset, {"$select": "trip_start_timestamp, count(*) as n", "$group": "trip_start_timestamp",
                                    "$order": "trip_start_timestamp", "$limit": 10}, timeout=900, tries=2))
    df["t"] = pd.to_datetime(df.pop("trip_start_timestamp"))
    df["n"] = pd.to_numeric(df["n"])
    df["dataset"] = dataset
    df.to_csv(f, index=False)
    return df


# --------------------------------------------------------------------------------------------------- loader
def load_city15(months=range(3, 12)) -> pd.Series:
    """City-wide ride-hail trips (pooled or not) per 15-min bin, for the bins in the pulled months."""
    fs = sorted((RAW / "tnp15").glob("*.parquet"))
    x = pd.concat([pd.read_parquet(f, columns=["t", "shared_trip_authorized", "n"]) for f in fs])
    x = x.drop_duplicates(["t", "shared_trip_authorized"])
    x = x[x.t.dt.month.isin(list(months))]
    return x.groupby("t").n.sum().rename("rh")


if __name__ == "__main__":
    cmd, *a = sys.argv[1:] or ["help"]
    if cmd == "tnp15":
        ds, y, mm = a
        m0, m1 = map(int, mm.split("-"))
        for m in range(m0, m1 + 1):
            pull_city15_month(ds, int(y), m)
    elif cmd == "rounding":
        for ds in (TNP_2018_22, TNP_2023_24):
            print(rounding_probe(ds).head(3).to_string(index=False))
    else:
        raise SystemExit(__doc__)
