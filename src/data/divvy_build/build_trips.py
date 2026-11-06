"""Step 3: the trip table, data/processed/divvy/trips/year=YYYY/month=MM/*.parquet: trips started in paths.WINDOW, one row
per trip id (dup_table). The folder is rewritten from scratch, so months from an older build or window never linger."""
import shutil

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


def dup_table(c):
    """Trip ids that occur more than once across the staged files: trips exported in two monthly files. Keep one row per
    trip_id, preferring duration_s >= 0, then the later source file."""
    c.execute(f"""
    CREATE OR REPLACE TABLE dup_ids AS
      SELECT trip_id FROM read_parquet('{W / 'stage'}/*.parquet') GROUP BY trip_id HAVING count(*) > 1""")
    c.execute(f"""
    CREATE OR REPLACE TABLE dup_keep AS
      SELECT * EXCLUDE (rn) FROM (
        SELECT t.*, row_number() OVER (PARTITION BY t.trip_id
                  ORDER BY (t.duration_s < 0), t.source_file DESC, t.started_at) rn
        FROM read_parquet('{W / 'stage'}/*.parquet') t SEMI JOIN dup_ids USING (trip_id)
      ) WHERE rn = 1""")


def build(c):
    """Write the trips of the window to trips/year=/month=/, replacing the folder."""
    shutil.rmtree(OUT, ignore_errors=True)
    c.execute(f"""
    COPY (
      SELECT *, year(started_at) AS year, month(started_at) AS month
      FROM (SELECT * FROM read_parquet('{W / 'stage'}/*.parquet') s
            WHERE NOT EXISTS (SELECT 1 FROM dup_ids d WHERE d.trip_id = s.trip_id)
            UNION ALL SELECT * FROM dup_keep)
      WHERE started_at >= TIMESTAMP '{paths.WINDOW[0]}' AND started_at < TIMESTAMP '{paths.WINDOW[1]}'
      ORDER BY started_at
    ) TO '{OUT}' (FORMAT parquet, COMPRESSION zstd, PARTITION_BY (year, month),
                  FILENAME_PATTERN 'trips_{{i}}', ROW_GROUP_SIZE 122880)""")


if __name__ == "__main__":
    c = con()
    (W / "tmp").mkdir(exist_ok=True)
    dup_table(c)
    build(c)
