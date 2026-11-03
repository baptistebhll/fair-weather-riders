"""Step 5: canonical stations across the three station-ID schemes (legacy numeric ids to 2020-11, mixed "v2" ids to
2025-05, "CHI..." ids after). v2/chi ids are sometimes re-used for another station, so the unit is (scheme, id, name).
These incarnations are linked (union-find) when they are <= 50 m apart with similar names (rapidfuzz >= 80), share an id
within 50 m, or share a name within 300 m. A canonical station's key is the "<scheme>:<id>" of its latest incarnation.

Outputs in data/processed/divvy/: stations.parquet, station_ids.parquet (crosswalk to station_key) and
hourly_counts.parquet (city-wide trips per hour x rider x bike type)."""
import re, time
import duckdb
import numpy as np
import pandas as pd
from rapidfuzz import fuzz

from src.utils import paths
ROOT = paths.DIVVY
W = ROOT / "_work"
TRIPS = str(ROOT / "trips" / "*" / "*" / "*.parquet")

TEST_RE = (r"TEST|HQ QR|WAREHOUSE|BIKE.CHECKING|CASSETTE REPAIR|MTL-ECO|WATSON|^BASE - |DIVVY PARTS|"
           r"MAP FRAME|^OH |DEPOT|VALET|STAFF & VISITORS|MOBILE STATION|SCOOTERS CLASSIC|DIVVY 001")


def norm(name):
    """Station name for matching: lower case, without '(Temp)' or charging tags, '&' written as 'and'."""
    if not isinstance(name, str):
        return ""
    s = name.lower()
    s = re.sub(r"\((temp|\*)\)|\*|- charging|\(.*?test.*?\)", " ", s)
    s = s.replace("dusable lake shore", "lake shore").replace("&", " and ")
    s = re.sub(r"\bst\b\.?", "st", s)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def con():
    """DuckDB connection on the station build database (_work/stations.duckdb)."""
    c = duckdb.connect(str(W / "stations.duckdb"))
    c.execute(f"SET memory_limit='3GB'; SET threads=3; SET TimeZone='America/Chicago'; "
              f"SET temp_directory='{W / 'tmp'}'; SET preserve_insertion_order=false")
    return c


def incarnations(c):
    """one row per incarnation with trips, dates, coordinates."""
    c.execute(f"""
    CREATE OR REPLACE VIEW ends AS
      SELECT id_scheme, start_station_id sid, start_station_name snm, start_lat lat, start_lng lng,
             rideable_type rt, started_at ts, 1 AS is_start
      FROM read_parquet('{TRIPS}') WHERE start_station_id IS NOT NULL OR start_station_name IS NOT NULL
      UNION ALL
      SELECT id_scheme, end_station_id, end_station_name, end_lat, end_lng, rideable_type, started_at, 0
      FROM read_parquet('{TRIPS}') WHERE end_station_id IS NOT NULL OR end_station_name IS NOT NULL""")
    # legacy coordinates: 2020 docked-trip median (latest location) else latest official station file
    c.execute(f"""
    CREATE OR REPLACE TABLE legacy_coords AS
      WITH f AS (SELECT id, lat, lng, capacity, online_date,
                        row_number() OVER (PARTITION BY id ORDER BY period_end DESC) rn
                 FROM read_parquet('{W / 'station_files.parquet'}') WHERE lat IS NOT NULL),
           od AS (SELECT id, min(online_date) online_date FROM read_parquet('{W / 'station_files.parquet'}') GROUP BY 1),
           t AS (SELECT sid, median(lat) lat, median(lng) lng FROM ends
                 WHERE id_scheme='legacy' AND rt='docked_bike' AND lat IS NOT NULL GROUP BY 1)
      SELECT coalesce(t.sid, f.id) sid, coalesce(t.lat, f.lat) lat, coalesce(t.lng, f.lng) lng,
             CASE WHEN t.lat IS NOT NULL THEN 'trips_2020_median' ELSE 'station_file_latest' END coord_src,
             f.capacity, od.online_date, f.lat file_lat, f.lng file_lng
      FROM t FULL JOIN (SELECT * FROM f WHERE rn=1) f ON f.id = t.sid
      LEFT JOIN od ON od.id = coalesce(t.sid, f.id)""")
    c.execute("""
    CREATE OR REPLACE TABLE inc AS
        SELECT id_scheme, coalesce(sid, '') sid,
               CASE WHEN id_scheme='legacy' THEN '' ELSE coalesce(snm, '') END inc_name,
               count(*) FILTER (is_start=1) n_start, count(*) FILTER (is_start=0) n_end,
               min(ts) first_seen, max(ts) last_seen,
               mode(snm) name_mode, arg_max(snm, ts) latest_name, list(DISTINCT snm) AS name_list,
               median(lat) FILTER (rt IN ('classic_bike','docked_bike')) lat_dock,
               median(lng) FILTER (rt IN ('classic_bike','docked_bike')) lng_dock,
               median(lat) FILTER (round(lat, 3) <> lat OR round(lng, 3) <> lng) lat_precise,
               median(lng) FILTER (round(lat, 3) <> lat OR round(lng, 3) <> lng) lng_precise,
               median(lat) lat_all, median(lng) lng_all
        FROM ends GROUP BY 1, 2, 3""")
    df = c.execute("""
      SELECT i.*, l.lat l_lat, l.lng l_lng, l.coord_src l_src, l.capacity, l.online_date
      FROM inc i LEFT JOIN legacy_coords l ON i.id_scheme='legacy' AND l.sid = i.sid""").df()
    leg = df.id_scheme == "legacy"
    df["lat"] = np.where(leg, df.l_lat, df.lat_dock.fillna(df.lat_precise).fillna(df.lat_all))
    df["lng"] = np.where(leg, df.l_lng, df.lng_dock.fillna(df.lng_precise).fillna(df.lng_all))
    df["coord_src"] = np.where(leg, df.l_src,
                               np.where(df.lat_dock.notna(), "median_classic_docked",
                                        np.where(df.lat_precise.notna(), "median_ebike_gps",
                                                 "median_ebike_2dp_rounded")))
    df["coord_src"] = np.where(df.lat.isna(), None, df.coord_src)
    df["name"] = df.latest_name.fillna(df.name_mode)
    df["norm"] = df.name.map(norm)
    df["is_test"] = df.name.fillna("").str.upper().str.contains(TEST_RE, regex=True)
    df["is_public_rack"] = df.name.fillna("").str.contains(r"^Public Rack", regex=True)
    df["inc_id"] = np.arange(len(df))
    return df


def hav(lat1, lng1, lat2, lng2):
    """Great-circle distance in metres."""
    p = np.pi / 180
    a = np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lng2 - lng1) * p / 2) ** 2
    return 6371000 * 2 * np.arcsin(np.sqrt(a))


def link(df):
    """Link nearby incarnations by the three rules and merge them into clusters (union-find)."""
    d = df[df.lat.notna()][["inc_id", "id_scheme", "sid", "lat", "lng", "norm", "name", "is_test"]]
    c = duckdb.connect()
    c.register("d", d)
    pairs = c.execute("""
      SELECT a.inc_id a, b.inc_id b, a.norm na, b.norm nb, a.id_scheme sa, b.id_scheme sb, a.sid ida, b.sid idb,
             a.lat lat1, a.lng lng1, b.lat lat2, b.lng lng2
      FROM d a JOIN d b ON a.inc_id < b.inc_id AND abs(a.lat - b.lat) < 0.003 AND abs(a.lng - b.lng) < 0.004
      WHERE NOT a.is_test AND NOT b.is_test""").df()
    pairs["dist"] = hav(pairs.lat1, pairs.lng1, pairs.lat2, pairs.lng2)
    pairs["sim"] = [fuzz.token_sort_ratio(x, y) for x, y in zip(pairs.na, pairs.nb)]
    same_id = (pairs.sa == pairs.sb) & (pairs.ida == pairs.idb) & (pairs.ida != "")
    r1 = (pairs.dist <= 50) & (pairs.sim >= 80)
    r2 = same_id & (pairs.dist <= 50)
    r3 = (pairs.na == pairs.nb) & (pairs.na != "") & (pairs.dist <= 300)
    pairs["rule"] = np.select([r1, r2, r3], ["name_dist", "same_id", "name_moved"], default=None)
    L = pairs[pairs.rule.notna()]
    parent = {i: i for i in df.inc_id}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in zip(L.a, L.b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    df["cluster"] = df.inc_id.map(find)
    return df, pairs


def canonical(df):
    """Give each cluster the key of its most recent incarnation, newest ID scheme first."""
    rank = {"chi": 3, "v2": 2, "legacy": 1}
    df["_r"] = df.id_scheme.map(rank)
    df["n_trips"] = df.n_start + df.n_end
    lead = (df.sort_values(["cluster", "last_seen", "_r", "n_trips"], ascending=[True, False, False, False])
              .groupby("cluster").head(1))
    lead = lead.assign(station_key=lead.id_scheme + ":" + lead.sid.replace("", "NA"))
    # disambiguate keys shared by several clusters (id re-use)
    dup = lead.station_key.duplicated(keep=False)
    lead.loc[dup, "station_key"] = lead.loc[dup, "station_key"] + "#" + \
        lead[dup].groupby("station_key").cumcount().add(1).astype(str)
    df = df.merge(lead[["cluster", "station_key"]], on="cluster", how="left")
    return df


def build_tables(c, df, pairs):
    # ---- station_ids crosswalk: one row per (scheme, id, name) actually observed in trips
    """Write the crosswalk (station_ids), the station catalogue (stations) and the hourly counts."""
    c.execute("""
    CREATE OR REPLACE TABLE idn AS
      SELECT id_scheme, sid, snm, count(*) n_endpoints, min(ts) first_seen, max(ts) last_seen
      FROM ends GROUP BY ALL""")
    c.register("incdf", df[["id_scheme", "sid", "inc_name", "station_key", "lat", "lng", "coord_src"]])
    xw = c.execute("""
      SELECT n.id_scheme, n.sid AS station_id, n.snm AS station_name, i.station_key,
             n.n_endpoints, n.first_seen, n.last_seen, i.lat inc_lat, i.lng inc_lng, i.coord_src inc_coord_src
      FROM idn n JOIN incdf i ON i.id_scheme = n.id_scheme AND i.sid = coalesce(n.sid, '')
           AND (n.id_scheme = 'legacy' OR i.inc_name = coalesce(n.snm, ''))
      ORDER BY station_key, first_seen""").df()
    xw.to_parquet(ROOT / "station_ids.parquet", index=False)

    # ---- stations: one row per canonical station
    def agg(g):
        g = g.sort_values("last_seen")
        latest = g.iloc[-1]
        coords = g[g.lat.notna()]
        w = coords.n_trips.values
        cap = g[g.id_scheme == "legacy"].capacity.dropna()
        return pd.Series({
            "name": latest["name"],
            "names": sorted({n for ns in g.name_list for n in (ns if ns is not None else []) if n}),
            "lat": np.median(coords.lat) if len(coords) else np.nan,
            "lng": np.median(coords.lng) if len(coords) else np.nan,
            "lat_latest": latest.lat, "lng_latest": latest.lng,
            "diameter_m": (hav(coords.lat.min(), coords.lng.min(), coords.lat.max(), coords.lng.max())
                           if len(coords) > 1 else 0.0),
            "first_seen": g.first_seen.min(), "last_seen": g.last_seen.max(),
            "n_trips_start": int(g.n_start.sum()), "n_trips_end": int(g.n_end.sum()),
            "legacy_ids": sorted(set(g[g.id_scheme == "legacy"].sid)),
            "v2_ids": sorted(set(g[g.id_scheme == "v2"].sid)),
            "chi_ids": sorted(set(g[g.id_scheme == "chi"].sid)),
            "n_incarnations": len(g),
            "capacity_2017": cap.iloc[-1] if len(cap) else np.nan,
            "online_date_file": g.online_date.min(),
            "coord_src": latest.coord_src,
            "is_test": bool(g.is_test.any()), "is_public_rack": bool(g.is_public_rack.all()),
        })
    st = df.groupby("station_key").apply(agg, include_groups=False).reset_index()
    st.to_parquet(ROOT / "stations.parquet", index=False)

    # ---- hourly counts (city-wide)
    c.execute(f"""
    COPY (
      SELECT date_trunc('hour', started_at) AS hour, rider, rideable_type, era,
             count(*) AS trips,
             count(*) FILTER (start_station_id IS NULL) AS trips_no_start_station,
             sum(duration_s) / 3600.0 AS duration_h_sum,
             median(duration_s) AS duration_s_median
      FROM read_parquet('{TRIPS}') GROUP BY ALL ORDER BY hour, rider, rideable_type
    ) TO '{ROOT / 'hourly_counts.parquet'}' (FORMAT parquet)""")
    return xw, st


if __name__ == "__main__":
    t0 = time.time()
    c = con()
    df = incarnations(c)
    print(f"incarnations: {len(df)} ({time.time()-t0:.0f}s)", flush=True)
    df, pairs = link(df)
    df = canonical(df)
    df.drop(columns=["name_list"]).to_parquet(W / "station_incarnations.parquet", index=False)
    pairs.to_parquet(W / "station_link_pairs.parquet", index=False)
    xw, st = build_tables(c, df, pairs)
    print(f"crosswalk rows {len(xw)}, canonical stations {len(st)} ({time.time()-t0:.0f}s)")
