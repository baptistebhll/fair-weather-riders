#!/usr/bin/env bash
# Rebuild every dataset and result used by results.ipynb, in order. Run from the repository root:
#     bash src/scripts/run_all.sh            # everything (~1.5 h, most of it downloads and the Divvy build)
#     bash src/scripts/run_all.sh analyses   # only the four research-question modules (~7 min), data in place
# Downloads skip files that already exist.
set -euo pipefail
PY=${PYTHON:-python}

if [[ "${1:-all}" != "analyses" ]]; then
  # Divvy trips: download, harmonise, stations
  for step in download extract stage station_files build_trips stations; do
    $PY -m src.data.divvy_build.$step
  done
  # weather and the shared post-2020 trip table
  $PY -m src.data.weather_loop
  $PY -m src.data.trip_tables
  # RQ1: 1-minute rain gauges (Mar-Nov of each season) and city-wide ride-hail counts per 15 min
  for st in MDW ORD; do
    for y in 2014 2015 2016 2017 2018 2019 2021 2022 2023 2024; do $PY -m src.data.rain_1min pull $st $y; done
  done
  $PY -m src.data.rain_1min build
  $PY -m src.data.portal_tnp tnp15 m6dm-c72p 2019 4-10
  $PY -m src.data.portal_tnp tnp15 m6dm-c72p 2022 4-4
  $PY -m src.data.portal_tnp tnp15 n26f-ihde 2024 4-4
  $PY -m src.data.portal_tnp rounding
fi

for rq in rq1_rain rq2_wind rq3_ebike rq4_demographics; do
  echo "== $rq"
  $PY -m src.models.$rq
done
