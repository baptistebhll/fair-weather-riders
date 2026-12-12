#!/usr/bin/env bash
# Rebuild every dataset and result used by results.ipynb, in order. Run from the repository root:
#     bash src/scripts/run_all.sh            # everything (most of the time is the ride-hail counts)
#     bash src/scripts/run_all.sh analyses   # only the three research-question modules, data in place
# Downloads skip files that already exist.
set -euo pipefail
PY=${PYTHON:-python}

if [[ "${1:-all}" != "analyses" ]]; then
  # Divvy trips: download, harmonise, stations
  for step in download extract stage build_trips stations; do
    $PY -m src.data.divvy.$step
  done
  # weather and the shared trip table
  $PY -m src.data.weather.weather_loop
  $PY -m src.data.panels.trip_tables
  # RQ1: 1-minute rain gauges (Mar-Nov) and city-wide ride-hail counts per 15 min (Apr-Oct, the onset months)
  for st in MDW ORD; do
    for y in 2023 2024; do $PY -m src.data.rain.rain_1min pull $st $y; done
  done
  $PY -m src.data.rain.rain_1min build
  for y in 2023 2024; do $PY -m src.data.ridehail.portal_tnp tnp15 n26f-ihde $y 4-10; done
fi

for rq in rq1_rain rq2_wind rq3_ebike; do
  echo "== $rq"
  $PY -m src.models.$rq
done
