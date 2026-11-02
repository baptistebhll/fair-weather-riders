"""Step 4: the harmonised trip table, data/processed/divvy/trips/year=YYYY/month=MM/*.parquet. Pre-2020 trips get
station coordinates from the official station file closest to the trip's quarter, else from the median position of the
same station id in 2020 trips (coord_src); post-2020 coordinates are as reported. Duplicate trip ids keep one row
(dup_table)."""
import sys, time
import duckdb

from src.utils import paths
ROOT = paths.DIVVY
W = ROOT / "_work"
OUT = ROOT / "trips"


def con():
    """DuckDB connection on the trip build database (_work/build.duckdb)."""
    c = duckdb.connect(str(W / "build.duckdb"))
    c.execute("SET memory_limit='3GB'; SET threads=3; SET TimeZone='America/Chicago'; "
              f"SET temp_directory='{W / 'tmp'}'; SET preserve_insertion_order=false")
    return c


def lookup_tables(c):
    """Coordinates of each pre-2020 station id per quarter: nearest official file, else its 2020 trips."""
    c.execute(f"CREATE OR REPLACE TABLE stfile AS SELECT * FROM read_parquet('{W / 'station_files.parquet'}')")
    # quarters 2013Q2 .. 2019Q4
    c.execute("""
    CREATE OR REPLACE TABLE quarters AS
      SELECT y*10+q AS yq, make_date(y, 3*q-2, 1) + INTERVAL 45 DAY AS qmid
      FROM range(2013, 2020) t(y), range(1, 5) s(q)""")
    c.execute("""
    CREATE OR REPLACE TABLE st_nearest AS
      SELECT id AS station_id, yq, lat, lng, capacity, file AS st_file
      FROM (
        SELECT f.*, q.yq,
               row_number() OVER (PARTITION BY f.id, q.yq
                   ORDER BY abs(date_diff('day', q.qmid::DATE,
                        (f.period_start + (f.period_end - f.period_start) / 2)::DATE)), f.period_end DESC) rn
        FROM stfile f CROSS JOIN quarters q
        WHERE f.lat IS NOT NULL AND f.lng IS NOT NULL
      ) WHERE rn = 1""")
    c.execute(f"""
    CREATE OR REPLACE TABLE st_2020 AS
      SELECT station_id, median(lat) lat, median(lng) lng, count(*) n
      FROM (
        SELECT start_station_id station_id, start_lat lat, start_lng lng
        FROM read_parquet('{W / 'stage'}/*.parquet')
        WHERE era='post2020' AND started_at < TIMESTAMP '2020-12-01'
          AND rideable_type='docked_bike' AND regexp_full_match(start_station_id, '[0-9]+')
        UNION ALL
        SELECT end_station_id, end_lat, end_lng
        FROM read_parquet('{W / 'stage'}/*.parquet')
        WHERE era='post2020' AND started_at < TIMESTAMP '2020-12-01'
          AND rideable_type='docked_bike' AND regexp_full_match(end_station_id, '[0-9]+')
      ) WHERE lat IS NOT NULL GROUP BY 1""")
    c.execute("""
    CREATE OR REPLACE TABLE st_lookup AS
      WITH ids AS (SELECT DISTINCT station_id FROM st_nearest UNION SELECT station_id FROM st_2020)
      SELECT i.station_id, q.yq,
             coalesce(n.lat, s.lat) lat, coalesce(n.lng, s.lng) lng, n.capacity,
             CASE WHEN n.lat IS NOT NULL THEN 'station_file' WHEN s.lat IS NOT NULL THEN 'trips_2020' END coord_src
      FROM ids i CROSS JOIN quarters q
      LEFT JOIN st_nearest n ON n.station_id = i.station_id AND n.yq = q.yq
      LEFT JOIN st_2020 s ON s.station_id = i.station_id""")


def dup_table(c):
    """Trip ids that occur more than once across the staged files: trips exported in two monthly files, a bogus
    December 2020 copy with a negative duration, and exact duplicate lines in three old quarterly files.
    Keep one row per trip_id, preferring duration_s >= 0, then the later source file."""
    c.execute(f"""
    CREATE OR REPLACE TABLE dup_ids AS
      SELECT trip_id, count(*) n_copies FROM read_parquet('{W / 'stage'}/*.parquet')
      GROUP BY trip_id HAVING count(*) > 1""")
    c.execute(f"""
    CREATE OR REPLACE TABLE dup_keep AS
      SELECT * EXCLUDE (rn) FROM (
        SELECT t.*, row_number() OVER (PARTITION BY t.trip_id
                  ORDER BY (t.duration_s < 0), t.source_file DESC, t.started_at) rn
        FROM read_parquet('{W / 'stage'}/*.parquet') t SEMI JOIN dup_ids USING (trip_id)
      ) WHERE rn = 1""")
    c.execute("CREATE OR REPLACE TABLE dup_log AS SELECT d.*, k.source_file kept_from FROM dup_ids d JOIN dup_keep k USING (trip_id)")


SCHEME = """CASE WHEN t.era = 'pre2020' OR t.source_file LIKE 'Divvy%' THEN 'legacy'
                 WHEN left(t.source_file, 6) <= '202011' THEN 'legacy'
                 WHEN left(t.source_file, 6) <= '202505' THEN 'v2'
                 ELSE 'chi' END"""


def build(c, years):
    """Write the harmonised trips of the given years to trips/year=/month=/, one schema for all eras."""
    OUT.mkdir(parents=True, exist_ok=True)
    for y in years:
        t0 = time.time()
        c.execute(f"""
        COPY (
          WITH t AS (
            SELECT * FROM read_parquet('{W / 'stage'}/*.parquet') s
            WHERE started_at >= TIMESTAMP '{y}-01-01' AND started_at < TIMESTAMP '{y+1}-01-01' AND NOT EXISTS (SELECT 1 FROM dup_ids d WHERE d.trip_id = s.trip_id)
            UNION ALL
            SELECT * FROM dup_keep WHERE started_at >= TIMESTAMP '{y}-01-01' AND started_at < TIMESTAMP '{y+1}-01-01'
          )
          SELECT t.trip_id, t.started_at, t.ended_at, t.duration_s, t.duration_s_reported,
                 t.start_station_id, t.start_station_name, t.end_station_id, t.end_station_name,
                 coalesce(t.start_lat, s.lat) AS start_lat, coalesce(t.start_lng, s.lng) AS start_lng,
                 coalesce(t.end_lat, e.lat) AS end_lat, coalesce(t.end_lng, e.lng) AS end_lng,
                 CASE WHEN t.era = 'post2020' THEN (CASE WHEN t.start_lat IS NOT NULL THEN 'reported' END)
                      ELSE s.coord_src END AS start_coord_src,
                 CASE WHEN t.era = 'post2020' THEN (CASE WHEN t.end_lat IS NOT NULL THEN 'reported' END)
                      ELSE e.coord_src END AS end_coord_src,
                 t.rider, t.user_type_raw, t.rideable_type, t.bike_id, t.gender, t.birth_year,
                 {SCHEME} AS id_scheme,
                 t.source_file, t.era,
                 year(t.started_at) AS year, month(t.started_at) AS month
          FROM t
          LEFT JOIN st_lookup s ON t.era = 'pre2020' AND s.station_id = t.start_station_id
               AND s.yq = year(t.started_at) * 10 + quarter(t.started_at)
          LEFT JOIN st_lookup e ON t.era = 'pre2020' AND e.station_id = t.end_station_id
               AND e.yq = year(t.started_at) * 10 + quarter(t.started_at)
          ORDER BY t.started_at
        ) TO '{OUT}' (FORMAT parquet, COMPRESSION zstd, PARTITION_BY (year, month),
                      OVERWRITE_OR_IGNORE, FILENAME_PATTERN 'trips_{{i}}', ROW_GROUP_SIZE 122880)""")
        print(f"year {y} done ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    c = con()
    (W / "tmp").mkdir(exist_ok=True)
    lookup_tables(c)
    dup_table(c)
    yrs = c.execute(f"SELECT DISTINCT year(started_at) y FROM read_parquet('{W / 'stage'}/*.parquet') ORDER BY 1").fetchall()
    yrs = [r[0] for r in yrs if r[0] is not None]
    if len(sys.argv) > 1:
        yrs = [int(a) for a in sys.argv[1:]]
    build(c, yrs)
