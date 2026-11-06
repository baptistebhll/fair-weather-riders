"""Step 4: the stations of January 2021 to May 2025, the period with a single station-ID system, so one ID is one station
(about 0.3% of trip ends sit on an ID shared by two places or on a second ID of the same place; we ignore them).
Outputs in data/processed/divvy/: stations.parquet and hourly_counts.parquet (trips per hour x rider x bike type)."""
import glob
import pandas as pd

from src.utils import paths

TEST_RE = (r"TEST|HQ QR|WAREHOUSE|BIKE.CHECKING|CASSETTE REPAIR|MTL-ECO|WATSON|^BASE - |DIVVY PARTS|"
           r"MAP FRAME|^OH |DEPOT|VALET|STAFF & VISITORS|MOBILE STATION|SCOOTERS CLASSIC|DIVVY 001")
ID_NAME = ["station_id", "name"]
ENDS = dict(n=("n", "sum"), n_start=("n_start", "sum"), lat=("lat", "median"), lng=("lng", "median"))


def station_ends(t):
    """One row per (id, name) in a month of trips: ends, trips started, median position (of classic bikes if any)."""
    classic = t.rideable_type.isin(["classic_bike", "docked_bike"])
    e = pd.concat([t[[f"{s}_{x}" for x in ("station_id", "station_name", "lat", "lng")]]
                   .set_axis(ID_NAME + ["lat", "lng"], axis=1).assign(n=1, n_start=int(s == "start"), classic=classic)
                   for s in ("start", "end")]).dropna(subset=["station_id"])
    out = e.groupby(ID_NAME, dropna=False).agg(**ENDS)
    return e[e.classic].groupby(ID_NAME, dropna=False)[["lat", "lng"]].median().combine_first(out).reset_index()


def main():
    """Read the trips month by month, then write the two tables."""
    ends, hours = [], []
    for f in sorted(glob.glob(paths.TRIPS_GLOB)):
        t = pd.read_parquet(f).drop(columns=["year", "month"], errors="ignore")
        ends.append(station_ends(t))
        hours.append(t.groupby([t.started_at.dt.floor("h").rename("hour"), "rider", "rideable_type"], dropna=False)
                      .size().rename("trips").reset_index())
    pd.concat(hours).to_parquet(paths.DIVVY / "hourly_counts.parquet", index=False)

    ends = pd.concat(ends).groupby(ID_NAME, dropna=False, as_index=False).agg(**ENDS).sort_values("n", ignore_index=True)
    name = ends.name.fillna("")
    ends = ends.assign(is_test=name.str.upper().str.contains(TEST_RE), is_public_rack=name.str.startswith("Public Rack"))
    st = ends.groupby("station_id", as_index=False).agg(      # sorted by trips: "last" is the busiest name
        name=("name", "last"), lat=("lat", "last"), lng=("lng", "last"), n_trips_start=("n_start", "sum"),
        is_test=("is_test", "any"), is_public_rack=("is_public_rack", "all"))
    st.to_parquet(paths.DIVVY / "stations.parquet", index=False)
    print(f"{len(st)} stations")


if __name__ == "__main__":
    main()
