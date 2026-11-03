"""RQ2, wind: how much a head- or tailwind changes a Divvy ride. The design and its formulas are in results.ipynb, 7.2.

Ride time: log duration on the headwind component, with fixed effects for the directed station pair and the date-hour,
one regression per year x bike x rider (SE clustered by date), pooled over years by inverse variance.

Run from the repository root:  python -m src.models.rq2_wind [--rebuild]   (~5 min, outputs in data/processed/rq2_wind/)
"""
from __future__ import annotations

import sys
import time

import pandas as pd

from src.data import divvy
from src.data.trip_tables import POST2020
from src.data.weather_loop import OUT as WEATHER
from src.utils import paths
from src.utils.geo import bearing_sql, hav_sql

OUT = paths.RQ[2]
S2S = OUT / "raw" / "trips_s2s.parquet"
ERA5 = WEATHER["era5"]

# ------------------------------------------------------------------------------------------------- sample
SAMPLE_SQL = """month BETWEEN 4 AND 10 AND hour(started_at) BETWEEN 6 AND 22
    AND skey IS NOT NULL AND ekey IS NOT NULL AND skey <> ekey AND km BETWEEN 1 AND 10
    AND dur_s BETWEEN 60 AND 7200 AND dur_s / 60 < 4 * km + 20"""


def build_s2s(c, out=S2S) -> pd.DataFrame:
    """Write the station-to-station trip table; return trips and medians by year x bike x rider.

    c: connection from divvy.con() (views trips, stations, station_ids). Up to 2020-07-12 the harmonised trips are
    read directly, afterwards tables/trips_post2020.parquet (same canonical coordinates for distance and bearing)."""
    paths.ensure(out.parent)
    c.execute(f"""
    COPY (
      WITH t AS (
        SELECT t.started_at,
               CASE WHEN t.era = 'pre2020' THEN t.duration_s_reported ELSE t.duration_s END AS dur_s, t.rider,
               CASE WHEN t.rideable_type = 'electric_bike' THEN 'ebike' ELSE 'classic' END AS bike,
               s.station_key AS skey, e.station_key AS ekey, t.year, t.month
        FROM trips t {divvy.STATION_KEY_JOIN}
        WHERE t.started_at < TIMESTAMP '2020-07-13' AND t.month BETWEEN 4 AND 10 AND t.rider IS NOT NULL),
      pre AS (
        SELECT t.started_at, t.dur_s::FLOAT AS dur_s, t.rider, t.bike, t.skey, t.ekey,
               ({hav_sql('a.lat', 'a.lng', 'b.lat', 'b.lng')})::FLOAT AS km,
               ({bearing_sql('a.lat', 'a.lng', 'b.lat', 'b.lng')})::FLOAT AS bear, t.year, t.month
        FROM t JOIN stations a ON a.station_key = t.skey JOIN stations b ON b.station_key = t.ekey
        WHERE NOT a.is_test AND NOT b.is_test AND NOT a.is_public_rack AND NOT b.is_public_rack)
      SELECT started_at, dur_s, rider, bike, skey, ekey, km, bear, year, month FROM pre WHERE {SAMPLE_SQL}
      UNION ALL
      SELECT started_at, dur_s, rider, bike, skey, ekey, km, bear_st AS bear, year, month
      FROM (SELECT *, dist_st_km AS km FROM read_parquet('{POST2020}'))
      WHERE bike <> 'scooter' AND NOT s_rack AND NOT e_rack AND {SAMPLE_SQL}
      ORDER BY started_at
    ) TO '{out}' (FORMAT parquet, COMPRESSION zstd)""")
    return c.sql(f"""SELECT year, bike, rider, count(*) n, median(dur_s) med_s, median(km) med_km FROM '{out}'
                     GROUP BY ALL ORDER BY ALL""").df()


# ------------------------------------------------------------------------------------------------- run
T0 = time.time()


def log(msg):
    """Print a message with the seconds since the start."""
    print(f"[{time.time() - T0:5.0f}s] {msg}", flush=True)


def step_trip_table(rebuild: bool):
    """Build the station-to-station trip table unless it exists (or rebuild is True)."""
    if S2S.exists() and not rebuild:
        log(f"trip table: reusing {S2S}")
        return
    c = divvy.con(memory_limit="4GB", threads=3, fresh=True)
    c.execute(f"SET temp_directory='{S2S.parent / 'duckdb_tmp'}'")      # the final sort may spill
    summary = build_s2s(c)
    log(f"trip table: {summary.n.sum():,} trips -> {S2S}")


def main(rebuild: bool = False):
    """Build the station-to-station trip table."""
    step_trip_table(rebuild)
    log("done")


if __name__ == "__main__":
    main(rebuild="--rebuild" in sys.argv[1:])
