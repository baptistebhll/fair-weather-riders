"""Step 3: parse the official 2013-2017 Divvy_Stations_* files in the zips (id, name, coordinates, capacity) into
_work/station_files.parquet; each file's period comes from its name (2016_Q3 -> July to September 2016)."""
import re
import pandas as pd

from src.utils import paths
ROOT = paths.DIVVY
CSV = ROOT / "_work" / "csv"
Q = {"Q1": (1, 3), "Q2": (4, 6), "Q3": (7, 9), "Q4": (10, 12), "Q1Q2": (1, 6), "Q3Q4": (7, 12)}


def period(name):
    """First and last day covered by a station file, from its name (2016_Q3, 2017_Q1Q2, 2013, ...)."""
    m = re.search(r"(20\d\d)[-_]?(Q\dQ?\d?)?", name)
    y = int(m.group(1)); q = m.group(2)
    if q:
        a, b = Q[q]
    else:
        a, b = (6, 12) if y == 2013 else (1, 12)  # 2013 = launch year (service began 2013-06-27)
    start = pd.Timestamp(y, a, 1)
    end = pd.Timestamp(y, b, 1) + pd.offsets.MonthEnd(0)
    return start, end


def main():
    """Read every Divvy_Stations_* file into one table, _work/station_files.parquet."""
    frames = []
    files = sorted(p for p in CSV.rglob("*") if p.name.lower().startswith("divvy_stations")
                   and p.suffix.lower() in (".csv", ".xlsx"))
    for p in files:
        df = pd.read_excel(p) if p.suffix.lower() == ".xlsx" else pd.read_csv(p, dtype=str)
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
        ren = {"datecreated": "online_date", "online date": "online_date"}
        df = df.rename(columns=ren)
        s, e = period(p.name)
        out = pd.DataFrame({
            "file": p.name, "period_start": s, "period_end": e,
            "id": df["id"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True),
            "name": df["name"].astype(str).str.strip(),
            "lat": pd.to_numeric(df["latitude"], errors="coerce"),
            "lng": pd.to_numeric(df["longitude"], errors="coerce"),
            "capacity": pd.to_numeric(df.get("dpcapacity"), errors="coerce"),
            "online_date_raw": df.get("online_date", pd.Series([None] * len(df))).astype(str),
            "city": df.get("city", pd.Series([None] * len(df))),
            "landmark": df.get("landmark", pd.Series([None] * len(df))).astype(str),
        })
        out["online_date"] = pd.to_datetime(out["online_date_raw"], errors="coerce", format="mixed")
        frames.append(out)
        print(f"{p.name:40s} {s.date()}..{e.date()} n={len(out):4d} cols={list(df.columns)}")
    allst = pd.concat(frames, ignore_index=True)
    allst.to_parquet(ROOT / "_work" / "station_files.parquet", index=False)
    print(len(allst), "rows;", allst["id"].nunique(), "distinct ids")


if __name__ == "__main__":
    main()
