# Data

The data are not in the repository. Everything can be rebuilt from public sources with the commands below, run from the
repository root. Set `FWR_DATA=/some/path` to keep the data folder somewhere else.

The short way: `bash src/scripts/run_all.sh` downloads and builds everything.
`bash src/scripts/run_all.sh analyses` only reruns the three research questions.

The code follows the same split: `src/data/` has one folder per dataset (`divvy`, `weather`, `rain`, `ridehail`), and
`src/data/panels/` joins them into the tables the analyses use.

## Divvy trips
Monthly zip files (about 860 MB) from https://divvy-tripdata.s3.amazonaws.com/, January 2021 to May 2025: the period with
one station-ID system. The bucket's file listing stops at November 2024, so the later months are downloaded by file name.

```
python -m src.data.divvy.download
python -m src.data.divvy.extract
python -m src.data.divvy.stage
python -m src.data.divvy.build_trips     # about 4 min
python -m src.data.divvy.stations        # about 1 min
```

This gives one trip table (`processed/divvy/trips/`), a station table and city-wide hourly counts. Section 4 of the
notebook describes the cleaning.

## Weather and the shared trip table
```
python -m src.data.weather.weather_loop     # hourly ERA5 weather at the Loop
python -m src.data.panels.trip_tables      # trips with station distance and bearing
```

## Extra data for RQ1
- One-minute rain gauges at Midway and O'Hare (Iowa Environmental Mesonet), March to November of 2023 and 2024:
  `python -m src.data.rain.rain_1min pull MDW 2024` for one station and year, then `python -m src.data.rain.rain_1min build` for the
  rain onsets.
- City-wide ride-hail counts per 15 minutes from the Chicago Data Portal. The portal counts the trips for us, so we only
  download the counts: `python -m src.data.ridehail.portal_tnp tnp15 n26f-ihde 2024 4-6`.

RQ2 and RQ3 only need the tables above. Each question runs as `python -m src.models.rq<n>_<topic>` and writes small CSV
files to `processed/rq<n>_<topic>/`.
