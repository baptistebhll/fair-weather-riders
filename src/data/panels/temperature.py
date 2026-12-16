# Prepare the temperature tables from the P2 Divvy and ERA5 data.
# Reuse existing tables when available; leave the shared P2 caches intact.
# First-time setup: build the P2 data with src/scripts/run_all.sh (see data/README.md).

import json

import numpy as np
import pandas as pd

from src.data.panels import trip_tables
from src.data.weather import weather_loop
from src.utils import paths

ROOT = paths.ROOT
DATA = paths.PROCESSED / 'temperature'
OUT = DATA / 'results'

MONTHS = [str(m) for m in pd.period_range('2021-01', '2025-05', freq='M')]

REQUIRED = ('hourly.parquet', 'docked_hourly.parquet', 'weather.parquet',
            'duration_sample.parquet', 'audit.csv', 'excluded_dst_dates.json')


# -------- Hourly counts and trip sample --------
def build_temperature_tables():
    DATA.mkdir(parents=True, exist_ok=True)
    w = weather_loop.load()
    w = w[w.time_local.between(pd.Timestamp('2021-01-01'), pd.Timestamp('2025-06-01'), inclusive='left')].copy()
    assert not w.time_local.duplicated().any()
    w['date'] = w.time_local.dt.normalize()

    # Exclude entire daylight-saving transition days: ambiguous/nonexistent local hours.
    calendar = pd.date_range('2021-01-01', '2025-06-01', freq='D')
    utc = calendar.tz_localize('America/Chicago').tz_convert('UTC')
    dst = calendar[:-1][(utc[1:] - utc[:-1]) != pd.Timedelta(days=1)]
    assert len(dst) == 9, f'Expected 9 DST transitions in the P2 window, found {len(dst)}'
    w['dst_day'] = w.date.isin(dst)
    w.to_parquet(DATA / 'weather.parquet', index=False)

    hour_parts = []
    dock_parts = []
    distance_parts = []
    samples = []
    audits = []

    for month in MONTHS:
        f = paths.TRIPS / f'{month}.parquet'
        raw = pd.read_parquet(f)
        d = pd.read_parquet(trip_tables.SLIM / f.name)
        d = d[d.bike.isin(['classic', 'ebike']) & d.rider.isin(['member', 'casual'])].copy()
        d['hour'] = d.started_at.dt.floor('h')
        d['date'] = d.hour.dt.normalize()
        d = d[~d.date.isin(dst)]

        hour_parts.append(d.groupby(['hour', 'rider', 'bike']).size().rename('trips').reset_index())
        dock = d[d.skey.notna() & ~d.s_rack]
        dock_parts.append(dock.groupby(['hour', 'rider', 'bike']).size().rename('trips').reset_index())

        # Use trips docked at both ends for station-to-station distances.
        q = d[d.skey.notna() & d.ekey.notna() & ~d.s_rack & ~d.e_rack & d.km.between(.1, 20)].copy()
        q = q.merge(w[['time_local', 'temperature_2m']], left_on='hour', right_on='time_local', validate='many_to_one')
        q['tbin'] = (np.floor(q.temperature_2m / 5) * 5).clip(-15, 30).astype(int)
        q['distance_bin'] = np.floor(q.km / .25).astype(int).clip(upper=79)
        distance_parts.append(q.groupby(['date', 'tbin', 'bike', 'distance_bin']).size().rename('n').reset_index())

        # Pick the same 10% sample for distance/duration on each run.
        # Hash trip fields: the slim-table row index does not match the raw trip IDs.
        take = pd.util.hash_pandas_object(d[['started_at', 'skey', 'ekey', 'dur_s', 'bike', 'rider']], index=False).to_numpy() % 10 == 0
        sr = d.loc[take].copy()
        sr['date'] = sr.started_at.dt.normalize()
        sr = sr[sr.bike.isin(['classic', 'ebike']) & sr.rider.isin(['member', 'casual']) &
              sr.skey.notna() & sr.ekey.notna() & ~sr.s_rack & ~sr.e_rack &
              sr.km.between(1, 10) & (sr.dur_s / 60 < 4 * sr.km + 20) &
              sr.started_at.dt.hour.between(6, 22) & ~sr.date.isin(dst)]
        samples.append(sr)
        audits.append(dict(month=f.stem, raw_trips=len(raw), valid_trips=len(d), docked_departures=len(dock),
                           distance_trips=len(q), duration_sample=len(sr)))
        print('Panels', f.stem, len(d), flush=True)
        assert len(d) > 0, f'No valid trips remain in {f.name}; investigate filters.'

    pd.concat(hour_parts).to_parquet(DATA / 'hourly.parquet', index=False)
    pd.concat(dock_parts).to_parquet(DATA / 'docked_hourly.parquet', index=False)
    pd.concat(distance_parts).to_parquet(DATA / 'distances.parquet', index=False)
    pd.concat(samples).to_parquet(DATA / 'duration_sample.parquet', index=False)
    pd.DataFrame(audits).to_csv(DATA / 'audit.csv', index=False)
    (DATA / 'excluded_dst_dates.json').write_text(json.dumps([str(d.date()) for d in dst]))


# -------- Reuse cached tables or build them from P2 --------
def prepare_data():
    if all((DATA / name).is_file() for name in REQUIRED):
        print('Using existing temperature tables.')
        return
    missing = [folder / f'{month}.parquet'
               for folder in (paths.TRIPS, trip_tables.SLIM)
               for month in MONTHS if not (folder / f'{month}.parquet').is_file()]
    if missing:
        raise FileNotFoundError(
            f'Missing {len(missing)} P2 monthly tables. First prepare the P2 Divvy '
            'and weather data with src/scripts/run_all.sh (see data/README.md). '
            f'Example missing file: {missing[0]}')
    build_temperature_tables()


# Group temperatures into 5-degree bands.
def tbins(x):
    return (np.floor(x / 5) * 5).clip(-15, 30).astype(int)


# Save the tables used by the figures and conclusions.
def save(frame, name):
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / f'{name}.csv', index=False)
    return frame


# Fill missing hour/rider/bike combinations with zero departures, then join the weather.
def load_hourly(docked=False):
    raw = pd.read_parquet(DATA / ('docked_hourly.parquet' if docked else 'hourly.parquet'))
    w = pd.read_parquet(DATA / 'weather.parquet').rename(columns={'time_local': 'hour', 'temperature_2m': 'temp',
                                                              'wind_speed_10m': 'wind', 'snowfall': 'snow'})
    w = w[~w.dst_day].copy()

    idx = pd.MultiIndex.from_product([w.hour, ['member', 'casual'], ['classic', 'ebike']], names=['hour', 'rider', 'bike'])
    x = raw.groupby(['hour', 'rider', 'bike']).trips.sum().reindex(idx, fill_value=0).reset_index()
    x = x.merge(w, on='hour', validate='many_to_one')
    assert x[['temp', 'rain', 'snow', 'wind']].notna().all().all()
    x['tbin'] = tbins(x.temp)
    x['ym'] = x.hour.dt.strftime('%Y-%m')
    x['dow'] = x.hour.dt.day_of_week
    x['hour_dow'] = x.hour.dt.hour.astype(str) + '_' + x.dow.astype(str)
    return x


# -------- Daily departures and weather --------
def daily_panel():
    h = load_hourly()
    counts = h.groupby(['date', 'rider']).trips.sum().unstack().fillna(0)
    counts['total'] = counts.sum(axis=1)

    w = pd.read_parquet(DATA / 'weather.parquet')
    day = w[w.time_local.dt.hour.between(6, 21)].groupby('date').agg(
        temp=('temperature_2m', 'mean'), wind=('wind_speed_10m', 'mean'))
    sums = w.groupby('date').agg(rain=('rain', 'sum'), snow=('snowfall', 'sum'), dst_day=('dst_day', 'any'))
    day = day.join(sums)

    # Calculate the previous week before removing DST days, so the seven days stay consecutive.
    day['recent_mean'] = day.temp.shift(1).rolling(7, min_periods=7).mean()
    day['delta'] = day.temp - day.recent_mean
    d = counts.join(day).reset_index()
    d = d[~d.dst_day].copy()
    d['tbin'] = tbins(d.temp)
    d['ym'] = d.date.dt.strftime('%Y-%m')
    d['year'] = d.date.dt.year
    d['dow'] = d.date.dt.day_of_week
    from pandas.tseries.holiday import USFederalHolidayCalendar
    d['holiday'] = d.date.isin(USFederalHolidayCalendar().holidays('2021-01-01', '2025-06-01')).astype(int)
    d['week'] = d.date.dt.to_period('W').astype(str)
    d['season'] = np.where(d.date.dt.month.isin([3, 4, 5]), 'spring', np.where(d.date.dt.month.isin([9, 10, 11]), 'autumn', 'other'))
    assert d[['temp', 'wind', 'rain', 'snow']].notna().all().all()
    assert (d.total > 0).all(), 'Unexpected zero-trip day: investigate missing data before fitting.'
    save(d, 'daily_panel')
    return d


if __name__ == "__main__":
    prepare_data()
