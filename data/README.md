# Data

The data (about 7 GB) are not in the repository. Everything can be rebuilt from public sources with the commands
below, run from the repository root. Set `FWR_DATA=/some/path` to keep the data folder somewhere else.

The short way: `bash src/scripts/run_all.sh` downloads and builds everything (about 1.5 h).
`bash src/scripts/run_all.sh analyses` only reruns the four research questions (about 7 min).

## Divvy trips
Monthly or quarterly zip files (about 2 GB) from https://divvy-tripdata.s3.amazonaws.com/. The bucket's file listing
stops at November 2024, so the later months are downloaded by file name.

```
python -m src.data.divvy_build.download        # about 15 min
python -m src.data.divvy_build.extract
python -m src.data.divvy_build.stage
python -m src.data.divvy_build.station_files
python -m src.data.divvy_build.build_trips     # about 25 min
python -m src.data.divvy_build.stations
```

This gives one trip table (`processed/divvy/trips/`), a station table, and a table that maps every old station ID to
its station. Section 4 of the notebook describes the cleaning.

## Weather and the shared trip table
```
python -m src.data.weather_loop     # hourly weather at the Loop: ERA5 and Open-Meteo's default series
python -m src.data.trip_tables      # trips since July 2020 with station distance and bearing
```

## Extra data for RQ1
- One-minute rain gauges at Midway and O'Hare (Iowa Environmental Mesonet), March to November of 2014–19 and
  2021–24: `python -m src.data.rain_1min pull MDW 2019` for one station and year, then
  `python -m src.data.rain_1min build` for the rain onsets.
- City-wide ride-hail counts per 15 minutes from the Chicago Data Portal. The portal counts the trips for us, so we
  only download the counts: `python -m src.data.portal_tnp tnp15 m6dm-c72p 2019 4-10`
  (3–10 min per month). `python -m src.data.portal_tnp rounding` runs the timestamp check of notebook section 6.1.

RQ2 to RQ4 only need the tables above. Each question runs as `python -m src.models.rq<n>_<topic>` and writes small
CSV files to `processed/rq<n>_<topic>/`.
