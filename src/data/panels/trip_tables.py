"""Every trip of 60 s to 24 h with its bike class and station-to-station distance and bearing:
tables/trips_slim.parquet, shared by RQ2 and RQ3.

Run from the repository root:  python -m src.data.panels.trip_tables      (~1 min)"""
from __future__ import annotations

from src.data.divvy import load
from src.utils import paths
from src.utils.geo import bearing_sql, hav_sql

SLIM = paths.TABLES / "trips_slim.parquet"


def build():
    """Write tables/trips_slim.parquet; test stations are left out, dockless ends have no station."""
    c = load.con(memory_limit="6GB", threads=4)
    paths.ensure(paths.TABLES)
    c.execute(f"""
    COPY (
      SELECT t.started_at, t.duration_s::FLOAT AS dur_s, t.rider,
             CASE WHEN rideable_type IN ('docked_bike','classic_bike') THEN 'classic'
                  WHEN rideable_type='electric_bike' THEN 'ebike' ELSE 'scooter' END AS bike,
             t.start_station_id AS skey, t.end_station_id AS ekey,
             ({hav_sql('a.lat', 'a.lng', 'b.lat', 'b.lng')})::FLOAT AS km,
             ({bearing_sql('a.lat', 'a.lng', 'b.lat', 'b.lng')})::FLOAT AS bear,
             coalesce(a.is_public_rack, false) AS s_rack, coalesce(b.is_public_rack, false) AS e_rack, t.year, t.month
      FROM trips t LEFT JOIN stations a ON a.station_id = t.start_station_id
                   LEFT JOIN stations b ON b.station_id = t.end_station_id
      WHERE t.duration_s BETWEEN 60 AND 86400 AND NOT coalesce(a.is_test, false) AND NOT coalesce(b.is_test, false)
    ) TO '{SLIM}' (FORMAT parquet, COMPRESSION zstd)""")


if __name__ == "__main__":
    build()
