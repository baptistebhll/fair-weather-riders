"""Step 2: one harmonised parquet per trip CSV (_work/stage/). Every column is read as text and parsed with
try_strptime / try_cast, so a parse failure gives NULL (counted for each file) instead of stopping the run. A full run
empties _work/stage/ first, so files staged by an older version of this code are never mixed in."""
import csv, shutil, sys
from pathlib import Path
import duckdb

from src.utils import paths
ROOT = paths.DIVVY
CSV, STAGE = ROOT / "_work" / "csv", ROOT / "_work" / "stage"
STAGE.mkdir(parents=True, exist_ok=True)

FMTS = ("['%Y-%m-%d %H:%M:%S', '%Y-%m-%d %H:%M:%S.%f', '%Y-%m-%d %H:%M', "
        "'%m/%d/%Y %H:%M:%S', '%m/%d/%Y %H:%M']")

# lower-cased source header -> harmonised role
POST = {
    "ride_id": "trip_id", "rideable_type": "rtype", "started_at": "start", "ended_at": "end",
    "start_station_name": "ssname", "start_station_id": "ssid",
    "end_station_name": "esname", "end_station_id": "esid",
    "start_lat": "slat", "start_lng": "slng", "end_lat": "elat", "end_lng": "elng",
    "member_casual": "utype",
}


def read_header(p):
    """The header row of a CSV file."""
    with open(p, newline="", encoding="utf-8-sig") as f:
        return next(csv.reader(f))


def q(c):
    """Quote a column name for DuckDB SQL."""
    return '"' + c.replace('"', '""') + '"'


def build_sql(p, header, source):
    """SQL that reads one trip CSV as text, maps its header to the harmonised columns and parses each field."""
    role = {}
    for h in header:
        if h.strip().lower() not in POST:
            raise ValueError(f"unmapped column {h!r} in {p.name}")
        role[POST[h.strip().lower()]] = q(h)
    s = lambda r: f"nullif(trim({role[r]}), '')"                       # trimmed string, empty -> NULL
    d = lambda r: f"try_cast(nullif(trim({role[r]}), '') AS DOUBLE)"
    started = f"try_strptime(trim({role['start']}), {FMTS})"
    ended = f"try_strptime(trim({role['end']}), {FMTS})"
    colspec = "{" + ", ".join(f"'{h.replace(chr(39), chr(39)*2)}': 'VARCHAR'" for h in header) + "}"
    return f"""
    SELECT
      {s('trip_id')} AS trip_id,
      {started} AS started_at,
      {ended} AS ended_at,
      epoch(timezone('America/Chicago', {ended})) - epoch(timezone('America/Chicago', {started})) AS duration_s,
      {s('ssid')} AS start_station_id,
      {s('ssname')} AS start_station_name,
      {s('esid')} AS end_station_id,
      {s('esname')} AS end_station_name,
      {d('slat')} AS start_lat, {d('slng')} AS start_lng,
      {d('elat')} AS end_lat, {d('elng')} AS end_lng,
      CASE lower({s('utype')}) WHEN 'member' THEN 'member' WHEN 'casual' THEN 'casual' ELSE NULL END AS rider,
      {s('rtype')} AS rideable_type,
      '{source}' AS source_file
    FROM read_csv('{p}', header=true, columns={colspec}, delim=',', quote='"',
                  escape='"', strict_mode=false, null_padding=true, ignore_errors=false,
                  parallel=true)
    """


def main(only=None):
    """Stage every trip CSV listed in the survey into _work/stage/ and print the parse failures. With `only`, restage
    the CSVs whose name contains it and leave the other staged files alone."""
    if only is None:
        shutil.rmtree(STAGE)
        STAGE.mkdir()
    con = duckdb.connect()
    con.execute("SET memory_limit='3GB'; SET threads=3; SET TimeZone='America/Chicago'")
    for r in csv.DictReader(open(ROOT / "_work" / "survey.csv")):
        if r["role"] != "trips":
            continue
        p = CSV / Path(r["zip"]).stem / r["file"]
        if only and only not in p.name:
            continue
        # NB: the zip stem is part of both names because a zip can hold a CSV named after another month.
        zstem = Path(r["zip"]).stem
        out = STAGE / f"{zstem}__{p.stem}.parquet"
        sql = build_sql(p, read_header(p), f"{zstem}/{p.name}")
        con.execute(f"COPY ({sql}) TO '{out}' (FORMAT parquet, COMPRESSION zstd)")
        n, bad = con.execute(f"SELECT count(*), count(*) FILTER (started_at IS NULL OR ended_at IS NULL) FROM '{out}'").fetchone()
        print(f"{zstem:30s} rows={n:>9,d} (file {int(r['nlines']) - 1:>9,d}) bad times={bad}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
