"""Step 3: the trip table, one file per month in data/processed/divvy/trips/ (2021-01.parquet, ...): the trips that
started in that month of paths.WINDOW, one row per trip id. The folder is rewritten from scratch, so months from an
older build or window never linger."""
import shutil

import pandas as pd

from src.utils import paths

STAGE = paths.DIVVY / "_work" / "stage"


def months_in(f) -> set:
    """The months in which the trips of a staged file start. A monthly file also holds a few trips of the month before."""
    return set(pd.read_parquet(f, columns=["started_at"]).started_at.dt.to_period("M").dropna())


def one_row_per_trip(t: pd.DataFrame) -> pd.DataFrame:
    """A trip exported in two monthly files appears twice (211 trips, always within one month). Keep the copy with a
    non-negative duration, else the one from the later file."""
    t = t.assign(negative=t.duration_s < 0)
    t = t.sort_values(["negative", "source_file", "started_at"], ascending=[True, False, True])
    return t.drop_duplicates("trip_id").drop(columns="negative")


def main():
    """Write one file per month of the window."""
    shutil.rmtree(paths.TRIPS, ignore_errors=True)
    paths.TRIPS.mkdir(parents=True)
    files = sorted(STAGE.glob("*.parquet"))
    contains = {f: months_in(f) for f in files}
    first, last = pd.Period(paths.WINDOW[0], "M"), pd.Period(paths.WINDOW[1], "M") - 1
    for m in pd.period_range(first, last):
        t = pd.concat([pd.read_parquet(f) for f in files if m in contains[f]])
        t = one_row_per_trip(t[t.started_at.dt.to_period("M") == m]).sort_values("started_at")
        t.assign(year=m.year, month=m.month).to_parquet(paths.TRIPS / f"{m}.parquet", compression="zstd", index=False)
        print(m, f"{len(t):,} trips", flush=True)


if __name__ == "__main__":
    main()
