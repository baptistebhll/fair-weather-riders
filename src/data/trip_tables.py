"""Every trip from 2020-07-13 (the first e-bike) on, 60 s to 24 h, with bike class, rider, canonical station keys and
station-to-station distance and bearing: tables/trips_post2020.parquet, shared by RQ2 and RQ3.

Run from the repository root:  python -m src.data.trip_tables      (~1 min)"""
from __future__ import annotations

import time

from src.data import divvy
from src.utils import paths
from src.utils.geo import bearing_sql, hav_sql

POST2020 = paths.TABLES / "trips_post2020.parquet"


def build_post2020(c=None):
    """Write tables/trips_post2020.parquet; return trip counts and dockless shares by bike and rider."""
    c = c or divvy.con(memory_limit="6GB", threads=4)
    paths.ensure(paths.TABLES)
    c.execute(f"CREATE OR REPLACE TEMP TABLE st AS SELECT station_key, lat, lng, is_test, is_public_rack "
              f"FROM read_parquet('{paths.DIVVY / 'stations.parquet'}')")
    c.execute(f"""
    COPY (
    WITH t AS (
      SELECT t.started_at, t.duration_s AS dur_s, t.rider,
             CASE WHEN rideable_type IN ('docked_bike','classic_bike') THEN 'classic'
                  WHEN rideable_type='electric_bike' THEN 'ebike' ELSE 'scooter' END AS bike,
             s.station_key AS skey, e.station_key AS ekey,
             t.start_lat, t.start_lng, t.end_lat, t.end_lng
      FROM trips t {divvy.STATION_KEY_JOIN}
      WHERE t.era='post2020' AND t.started_at >= TIMESTAMP '2020-07-13' AND t.duration_s BETWEEN 60 AND 86400
    )
    SELECT t.started_at, t.dur_s::FLOAT AS dur_s, t.rider, t.bike, t.skey, t.ekey,
           t.start_lat::FLOAT AS slat, t.start_lng::FLOAT AS slng, t.end_lat::FLOAT AS elat, t.end_lng::FLOAT AS elng,
           ({hav_sql('a.lat', 'a.lng', 'b.lat', 'b.lng')})::FLOAT AS dist_st_km,
           ({bearing_sql('a.lat', 'a.lng', 'b.lat', 'b.lng')})::FLOAT AS bear_st,
           ({hav_sql('t.start_lat', 't.start_lng', 't.end_lat', 't.end_lng')})::FLOAT AS dist_gps_km,
           ({bearing_sql('t.start_lat', 't.start_lng', 't.end_lat', 't.end_lng')})::FLOAT AS bear_gps,
           coalesce(a.is_public_rack, false) AS s_rack, coalesce(b.is_public_rack, false) AS e_rack,
           year(t.started_at) AS year, month(t.started_at) AS month
    FROM t LEFT JOIN st a ON a.station_key=t.skey LEFT JOIN st b ON b.station_key=t.ekey
    WHERE NOT coalesce(a.is_test, false) AND NOT coalesce(b.is_test, false)
    ) TO '{POST2020}' (FORMAT parquet, COMPRESSION zstd)""")
    return c.sql(f"""SELECT bike, rider, count(*) n, avg((skey IS NULL)::INT) dockless_start,
                            avg((ekey IS NULL)::INT) dockless_end FROM '{POST2020}' GROUP BY ALL ORDER BY ALL""").df()


if __name__ == "__main__":
    t0 = time.time()
    print(build_post2020().to_string(), f"{time.time() - t0:.0f}s")
