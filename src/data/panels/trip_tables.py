"""Every trip of 60 s to 24 h with its bike class and station-to-station distance and bearing, one file per month in
tables/trips_slim/, shared by RQ2 and RQ3.

Run from the repository root:  python -m src.data.panels.trip_tables"""
from __future__ import annotations

import shutil

import pandas as pd

from src.data.divvy import load
from src.utils import geo, paths

SLIM = paths.TABLES / "trips_slim"
BIKE = {"classic_bike": "classic", "docked_bike": "classic", "electric_bike": "ebike"}   # anything else is a scooter


def slim(t: pd.DataFrame, st: pd.DataFrame) -> pd.DataFrame:
    """One month of trips with bike class, distance (km) and bearing between the two stations. Trips from or to a test
    station are left out; dockless ends have no station, so no distance."""
    t = t[t.duration_s.between(60, 86400)]
    a, b = st.reindex(t.start_station_id), st.reindex(t.end_station_id)       # the start and end station of each trip
    lat1, lng1, lat2, lng2 = (x.to_numpy(float) for x in (a.lat, a.lng, b.lat, b.lng))
    out = pd.DataFrame({
        "started_at": t.started_at.to_numpy(), "dur_s": t.duration_s.to_numpy("float32"), "rider": t.rider.to_numpy(),
        "bike": t.rideable_type.map(BIKE).fillna("scooter").to_numpy(),
        "skey": t.start_station_id.to_numpy(), "ekey": t.end_station_id.to_numpy(),
        "km": geo.distance_km(lat1, lng1, lat2, lng2).astype("float32"),
        "bear": geo.bearing(lat1, lng1, lat2, lng2).astype("float32"),
        "s_rack": a.is_public_rack.fillna(False).to_numpy(bool), "e_rack": b.is_public_rack.fillna(False).to_numpy(bool),
        "year": t.year.to_numpy(), "month": t.month.to_numpy()})
    test = a.is_test.fillna(False).to_numpy(bool) | b.is_test.fillna(False).to_numpy(bool)
    return out[~test]


def build():
    """Write tables/trips_slim/, one file per month."""
    shutil.rmtree(SLIM, ignore_errors=True)
    SLIM.mkdir(parents=True)
    st = load.stations().set_index("station_id")
    for f in load.trip_files():
        slim(pd.read_parquet(f), st).to_parquet(SLIM / f.name, compression="zstd", index=False)


if __name__ == "__main__":
    build()
