"""Step 2: one parquet per trip CSV (_work/stage/), with our column names and parsed times. A value that does not parse
becomes missing (counted for each file) instead of stopping the run. A full run empties _work/stage/ first, so files
staged by an older version of this code are never mixed in."""
import csv, shutil, sys
from pathlib import Path

import pandas as pd

from src.utils import paths
ROOT = paths.DIVVY
CSV, STAGE = ROOT / "_work" / "csv", ROOT / "_work" / "stage"
STAGE.mkdir(parents=True, exist_ok=True)

COLUMNS = ["trip_id", "started_at", "ended_at", "duration_s", "start_station_id", "start_station_name",
           "end_station_id", "end_station_name", "start_lat", "start_lng", "end_lat", "end_lng", "rider",
           "rideable_type", "source_file"]


def ride_seconds(start: pd.Series, end: pd.Series) -> pd.Series:
    """Ride time in seconds. The times are Chicago clock times, so a ride across a daylight-saving change is counted
    with its true length."""
    local = lambda t: t.dt.tz_localize("America/Chicago", ambiguous="NaT", nonexistent="NaT")
    return (local(end) - local(start)).dt.total_seconds()


def stage(path: Path, source: str) -> pd.DataFrame:
    """One trip CSV with the columns of the trip table."""
    t = pd.read_csv(path, dtype=str).rename(columns={"ride_id": "trip_id", "member_casual": "rider"})
    t = t.apply(lambda col: col.str.strip()).replace("", None)
    for c in ["started_at", "ended_at"]:
        t[c] = pd.to_datetime(t[c], format="ISO8601", errors="coerce")
    for c in ["start_lat", "start_lng", "end_lat", "end_lng"]:
        t[c] = pd.to_numeric(t[c], errors="coerce")
    t["duration_s"] = ride_seconds(t.started_at, t.ended_at)
    t["rider"] = t.rider.str.lower().where(t.rider.str.lower().isin(["member", "casual"]))
    t["source_file"] = source
    return t[COLUMNS]


def main(only=None):
    """Stage every trip CSV listed in the survey into _work/stage/ and print the parse failures. With `only`, restage
    the CSVs whose name contains it and leave the other staged files alone."""
    if only is None:
        shutil.rmtree(STAGE)
        STAGE.mkdir()
    for r in csv.DictReader(open(ROOT / "_work" / "survey.csv")):
        if r["role"] != "trips":
            continue
        # NB: the zip stem is part of both names because a zip can hold a CSV named after another month.
        zstem = Path(r["zip"]).stem
        p = CSV / zstem / r["file"]
        if only and only not in p.name:
            continue
        t = stage(p, f"{zstem}/{p.name}")
        t.to_parquet(STAGE / f"{zstem}__{p.stem}.parquet", compression="zstd", index=False)
        bad = (t.started_at.isna() | t.ended_at.isna()).sum()
        print(f"{zstem:30s} rows={len(t):>9,d} (file {int(r['nlines']) - 1:>9,d}) bad times={bad}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
