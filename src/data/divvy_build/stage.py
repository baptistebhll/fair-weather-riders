"""Step 2: one harmonised parquet per trip CSV (_work/stage/). Every column is read as text and parsed with
try_strptime / try_cast, so parse failures are counted (_work/stage_stats.csv) instead of silently coerced."""
import csv, sys, time
from pathlib import Path
import duckdb

from src.utils import paths
ROOT = paths.DIVVY
CSV, STAGE = ROOT / "_work" / "csv", ROOT / "_work" / "stage"
STAGE.mkdir(parents=True, exist_ok=True)

FMTS = ("['%Y-%m-%d %H:%M:%S', '%Y-%m-%d %H:%M:%S.%f', '%Y-%m-%d %H:%M', "
        "'%m/%d/%Y %H:%M:%S', '%m/%d/%Y %H:%M']")

# lower-cased source header -> harmonised role
PRE = {
    "trip_id": "trip_id", "01 - rental details rental id": "trip_id",
    "starttime": "start", "start_time": "start", "01 - rental details local start time": "start",
    "stoptime": "end", "end_time": "end", "01 - rental details local end time": "end",
    "bikeid": "bike", "01 - rental details bike id": "bike",
    "tripduration": "dur", "01 - rental details duration in seconds uncapped": "dur",
    "from_station_id": "ssid", "03 - rental start station id": "ssid",
    "from_station_name": "ssname", "03 - rental start station name": "ssname",
    "to_station_id": "esid", "02 - rental end station id": "esid",
    "to_station_name": "esname", "02 - rental end station name": "esname",
    "usertype": "utype", "user type": "utype",
    "gender": "gender", "member gender": "gender",
    "birthyear": "byear", "birthday": "byear", "05 - member details member birthday year": "byear",
}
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
    low = [h.strip().lower() for h in header]
    if "ride_id" in low:
        era, M = "post2020", POST
    else:
        era, M = "pre2020", PRE
    role = {}
    for h, l in zip(header, low):
        if l in M:
            role[M[l]] = q(h)
        else:
            raise ValueError(f"unmapped column {h!r} in {p.name}")
    def col(r, default="NULL"):
        return role.get(r, default)
    def s(r):  # trimmed string, empty -> NULL
        return f"nullif(trim({col(r)}), '')" if r in role else "NULL::VARCHAR"
    def d(r):
        return f"try_cast(nullif(trim({col(r)}), '') AS DOUBLE)" if r in role else "NULL::DOUBLE"
    started = f"try_strptime(trim({col('start')}), {FMTS})"
    ended = f"try_strptime(trim({col('end')}), {FMTS})"
    utype = s("utype")
    if era == "pre2020":
        rider = (f"CASE {utype} WHEN 'Subscriber' THEN 'member' WHEN 'Customer' THEN 'casual' "
                 f"ELSE NULL END")
        dur_rep = f"try_cast(replace(nullif(trim({col('dur')}), ''), ',', '') AS DOUBLE)"
        byear = f"try_cast(try_cast(nullif(trim({col('byear')}), '') AS DOUBLE) AS INTEGER)"
        rtype = "NULL::VARCHAR"
    else:
        rider = f"CASE lower({utype}) WHEN 'member' THEN 'member' WHEN 'casual' THEN 'casual' ELSE NULL END"
        dur_rep = "NULL::DOUBLE"
        byear = "NULL::INTEGER"
        rtype = s("rtype")
    cols = {h: "VARCHAR" for h in header}
    colspec = "{" + ", ".join(f"'{h.replace(chr(39), chr(39)*2)}': 'VARCHAR'" for h in header) + "}"
    sql = f"""
    SELECT
      {s('trip_id')} AS trip_id,
      {started} AS started_at,
      {ended} AS ended_at,
      epoch(timezone('America/Chicago', {ended})) - epoch(timezone('America/Chicago', {started})) AS duration_s,
      epoch({ended}) - epoch({started}) AS duration_s_naive,
      {dur_rep} AS duration_s_reported,
      {s('ssid')} AS start_station_id,
      {s('ssname')} AS start_station_name,
      {s('esid')} AS end_station_id,
      {s('esname')} AS end_station_name,
      {d('slat')} AS start_lat, {d('slng')} AS start_lng,
      {d('elat')} AS end_lat, {d('elng')} AS end_lng,
      {rider} AS rider,
      {utype} AS user_type_raw,
      {rtype} AS rideable_type,
      {s('bike')} AS bike_id,
      {s('gender')} AS gender,
      {byear} AS birth_year,
      '{source}' AS source_file,
      '{era}' AS era,
      trim({col('start')}) AS _start_raw,
      trim({col('end')}) AS _end_raw
    FROM read_csv('{p}', header=true, columns={colspec}, delim=',', quote='"',
                  escape='"', strict_mode=false, null_padding=true, ignore_errors=false,
                  parallel=true)
    """
    return era, sql


def main(only=None):
    """Stage every trip CSV listed in the survey into _work/stage/ and write the parse statistics."""
    con = duckdb.connect()
    con.execute("SET memory_limit='3GB'; SET threads=3; SET TimeZone='America/Chicago'")
    survey = list(csv.DictReader(open(ROOT / "_work" / "survey.csv")))
    trips = [r for r in survey if r["role"] == "trips"]
    stats = []
    statp = ROOT / "_work" / "stage_stats.csv"
    for r in trips:
        p = CSV / Path(r["zip"]).stem / r["file"]
        if only and only not in p.name:
            continue
        # NB: the 202601 zip contains a CSV misnamed 202501-divvy-tripdata.csv, so the
        # zip stem must be part of both the staged file name and source_file.
        zstem = Path(r["zip"]).stem
        source = f"{zstem}/{p.name}"
        out = STAGE / f"{zstem}__{p.stem}.parquet"
        header = read_header(p)
        era, sql = build_sql(p, header, source)
        t0 = time.time()
        if not out.exists():
            con.execute(f"""COPY (SELECT * EXCLUDE (_start_raw, _end_raw) FROM ({sql}))
                            TO '{out}' (FORMAT parquet, COMPRESSION zstd)""")
        # parse diagnostics from the raw strings (second pass over CSV, cheap)
        diag = con.execute(f"""
            SELECT count(*) n,
                   count(*) FILTER (started_at IS NULL) n_bad_start,
                   count(*) FILTER (ended_at IS NULL) n_bad_end,
                   count(*) FILTER (_start_raw LIKE '%.%') n_frac_start,
                   count(*) FILTER (length(_start_raw) - length(replace(_start_raw, ':', '')) = 1) n_hhmm_start,
                   count(*) FILTER (second(started_at) = 0 AND microsecond(started_at) = 0) n_sec0_start,
                   any_value(_start_raw) ex_start,
                   min(started_at) mn, max(started_at) mx
            FROM ({sql})""").fetchone()
        n = diag[0]
        stats.append(dict(file=source, zip=r["zip"], era=era, rows=n, wc_lines=int(r["nlines"]) - 1,
                          bad_start=diag[1], bad_end=diag[2], frac_sec_start=diag[3],
                          hhmm_only_start=diag[4], sec0_start=diag[5], example_start=diag[6],
                          min_start=diag[7], max_start=diag[8], header="|".join(header)))
        print(f"{source:60s} {era} rows={n:>9,d} wc={int(r['nlines'])-1:>9,d} bad={diag[1]}/{diag[2]} "
              f"hhmm={diag[4]} sec0={diag[5]} frac={diag[3]} ({time.time()-t0:.0f}s)", flush=True)
    if not only:
        with open(statp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(stats[0]))
            w.writeheader(); w.writerows(stats)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
