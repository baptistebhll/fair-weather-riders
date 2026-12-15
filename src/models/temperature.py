# Temperature and Divvy departures, using the prepared P2 data.
# Models, figures and conclusions for temperature_P3.ipynb.
# These estimates describe adjusted associations.
# P2 source: c933c0eec5a64af98b45d940a8a834b8f2d7f317.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import patsy
import statsmodels.api as sm
from scipy.special import expit, logit
from scipy.sparse import csr_matrix

from src.data.panels.temperature import DATA, OUT, load_hourly, save, tbins
from src.utils import plots

# -------- Shared methods --------

# Find three mild days followed by four cold  days, with at least 14 days between events.
def cold_events(d, threshold=5):
    q = d.set_index('date').sort_index()
    dates = []
    for date in q.index:
        window = pd.date_range(date - pd.Timedelta(days=3), date + pd.Timedelta(days=3))
        if not window.isin(q.index).all():
            continue
        temps = q.loc[window, 'temp'].to_numpy()
        if (temps[:3] > threshold).all() and (temps[3:] <= threshold).all():
            if not dates or (date - dates[-1]).days >= 14:
                dates.append(date)
    return dates


# Remove group means until the fixed-effect adjustment converges.
def absorb(A, groups, max_iter=200, tol=1e-8):
    operators = []
    for group in groups:
        code, levels = pd.factorize(group)
        assert (code >= 0).all()
        G = csr_matrix((np.ones(len(code)), (code, np.arange(len(code)))), shape=(len(levels), len(code)))
        operators.append((code, G, np.bincount(code)))

    Z = np.asarray(A, float).copy()
    for iteration in range(max_iter):
        previous = Z.copy()
        for code, G, n in operators:
            Z -= (G @ Z / n[:, None])[code]
        if np.max(np.abs(Z - previous)) < tol:
            return Z, iteration + 1
    raise RuntimeError('Fixed-effect absorption did not converge')


# -------- Models and predictions --------

REFERENCE = 17.5

SPLINE = 'bs(temp, knots=(-5, 5, 15, 25), degree=3, lower_bound=-30, upper_bound=45, include_intercept=False) - 1'
TEMP = ' + '.join(f's{i}' for i in range(7))
NUISANCE = 'C(ym) + C(dow) + holiday + daylight + np.log1p(rain) + np.log1p(snow) + wind'


# Build the temperature curves and approximate daylight length.
def features(frame):
    d = frame.copy()
    if 'daylight' not in d:
        # Approximate daylight length from the date; this is not measured sunshine.
        doy = d.date.dt.day_of_year.to_numpy()
        declination = .409 * np.sin(2 * np.pi * doy / 365.25 - 1.39)
        d['daylight'] = 24 / np.pi * np.arccos(-np.tan(np.radians(41.8781)) * np.tan(declination))
    basis = np.asarray(patsy.dmatrix(SPLINE, d))
    reference = np.asarray(patsy.dmatrix(SPLINE, pd.DataFrame({'temp': [REFERENCE]})))[0]
    for i in range(basis.shape[1]):
        d[f's{i}'] = basis[:, i] - reference[i]
    if 'autumn' in d:
        for power in range(1, 4):
            d[f'p{power}'] = ((d.temp - REFERENCE) / 10) ** power
            d[f'autumn_p{power}'] = d.autumn * d[f'p{power}']
    return d


# Fit the model, grouping uncertainty by calendar week.
def fit(frame, y, formula, kind='count', weights=None, name=''):
    d = features(frame)

    for column, term in [('holiday', 'holiday'), ('rain', 'np.log1p(rain)'), ('snow', 'np.log1p(snow)')]:
        if d[column].nunique() == 1 and ' + ' + term in formula:
            formula = formula.replace(' + ' + term, '')

    X = patsy.dmatrix(formula, d, return_type='dataframe')
    assert len(X) == len(d), 'Missing covariates in model.'
    rank = np.linalg.matrix_rank(X)
    assert rank == X.shape[1], f'{name}: rank-deficient design {rank}/{X.shape[1]}'
    groups = pd.factorize(d.week)[0]
    if kind == 'linear':
        model = sm.WLS(np.asarray(y, float), X, weights=np.asarray(weights, float))
        result = model.fit(cov_type='cluster', cov_kwds={'groups': groups})
    else:
        family = sm.families.Poisson() if kind == 'count' else sm.families.Binomial()
        result = sm.GLM(np.asarray(y, float), X, family=family).fit(
            maxiter=100, wls_method='qr', cov_type='cluster', cov_kwds={'groups': groups})
        assert result.converged, f'{name}: GLM did not converge.'
    assert np.isfinite(result.params).all() and np.isfinite(result.cov_params()).all().all()
    return result, X.design_info


# Build the prediction matrix for a chosen temperature or weather scenario.
def design_matrix(design, reference, changes=None):
    q = reference.copy()
    for key, value in (changes or {}).items():
        q[key] = value
    return np.asarray(patsy.build_design_matrices([design], features(q))[0])


# Average predictions over the same days at each temperature.
def marginal(result, design, reference, changes, kind='count'):
    X = design_matrix(design, reference, changes)
    eta = X @ np.asarray(result.params)
    if kind == 'count':
        mu = np.exp(eta)
        gradient = np.mean(mu[:, None] * X, axis=0)
    elif kind == 'share':
        mu = expit(eta)
        gradient = np.mean((mu * (1 - mu))[:, None] * X, axis=0)
    else:
        mu = eta
        gradient = X.mean(axis=0)

    estimate = float(mu.mean())
    se = np.sqrt(max(0., gradient @ np.asarray(result.cov_params()) @ gradient))
    if kind == 'count':
        lo, hi = np.exp(np.log(estimate) + np.array([-1., 1.]) * 1.96 * se / estimate)
    elif kind == 'share':
        lo, hi = expit(logit(estimate) + np.array([-1., 1.]) * 1.96 * se / (estimate * (1 - estimate)))
    else:
        lo, hi = estimate + np.array([-1., 1.]) * 1.96 * se
    return dict(estimate=estimate, lo=float(lo), hi=float(hi)), gradient


# Keep temperature bands with enough observed days.
def temperature_grid(d, minimum_days=20):
    rows = []
    for b, q in d.groupby('tbin'):
        if q.date.nunique() < minimum_days:
            continue
        t = float(q.temp.median()) if b in [-15, 30] else float(b + 2.5)
        if d.temp.min() <= t <= d.temp.max():
            rows.append(dict(tbin=int(b), temp=t, days=q.date.nunique()))
    return rows


# -------- 1: Daily departures --------
def demand(d):  
    
    rows = []
    for rider in ['member', 'casual']:
        model, design = fit(d, d[rider], f'{TEMP} + {NUISANCE}', name=f'demand_{rider}')
        for point in temperature_grid(d):
            value, _ = marginal(model, design, d, {'temp': point['temp']})
            rows.append(dict(rider=rider, **point, **value))
    return save(pd.DataFrame(rows), 'adjusted_01_demand')


# Count departures from docks between 06:00 and 23:59, by bike and rider type.
def bike_panel(d):
    h = load_hourly(docked=True)
    h = h[h.hour.dt.hour.between(6, 23)]
    counts = h.groupby(['date', 'rider', 'bike']).trips.sum().unstack('bike').reset_index()
    return counts.merge(d.drop(columns=['member', 'casual', 'total']), on='date', validate='many_to_one')


# -------- 2: Electric share and departure volumes --------
def ebikes(d):
    panel = bike_panel(d)
    rates, shares = [], []
    for rider in ['member', 'casual']:
        q = panel[panel.rider == rider].copy()
        for bike in ['classic', 'ebike']:
            model, design = fit(q, q[bike], f'{TEMP} + {NUISANCE}', name=f'docked_{rider}_{bike}')
            for point in temperature_grid(q):
                value, _ = marginal(model, design, q, {'temp': point['temp']})
                rates.append(dict(rider=rider, bike=bike, **point, **value))
        q = q[q['classic'] + q.ebike > 0]
        model, design = fit(q, q[['ebike', 'classic']], f'{TEMP} + {NUISANCE}', kind='share', name=f'share_{rider}')
        for point in temperature_grid(q):
            value, _ = marginal(model, design, q, {'temp': point['temp']}, 'share')
            shares.append(dict(rider=rider, **point, **{k: 100 * v for k, v in value.items()}))
    save(pd.DataFrame(rates), 'adjusted_02_rates')
    return save(pd.DataFrame(shares), 'adjusted_02_share')


# -------- 3: Season and recent weather --------
def context(d):
    q = d[(d.year <= 2024) & d.season.isin(['spring', 'autumn'])].copy()
    q['autumn'] = (q.season == 'autumn').astype(int)
    support = q.groupby(['tbin', 'season']).size().unstack(fill_value=0)
    common = support.index[support.min(axis=1) >= 20]
    formula = 'p1 + p2 + p3 + autumn_p1 + autumn_p2 + autumn_p3 + ' + NUISANCE
    rows = []
    for rider in ['member', 'casual']:
        model, design = fit(q, q[rider], formula, name=f'season_response_{rider}')
        for season, flag in [('spring', 0), ('autumn', 1)]:
            for b in common:
                value, _ = marginal(model, design, q, {'temp': b + 2.5, 'autumn': flag})
                rows.append(dict(rider=rider, season=season, tbin=int(b), temp=b + 2.5,
                                 days=int(support.loc[b, season]), **value))
    save(pd.DataFrame(rows), 'adjusted_03_seasons')
    # Year-month effects remove seasonal levels; both curves share the 17.5 C anchor.
    q = d.dropna(subset=['delta']).copy()
    q['change'] = np.select([q.delta < -2, q.delta > 2], ['cooler', 'warmer'], default='similar')
    reference = q[q.tbin == 10].copy()
    rows = []
    for rider in ['member', 'casual']:
        model, design = fit(q, q[rider], f'{TEMP} + C(change) + {NUISANCE}', name=f'recent_{rider}')
        for change in ['cooler', 'similar', 'warmer']:
            value, _ = marginal(model, design, reference, {'temp': 12.5, 'change': change})
            rows.append(dict(rider=rider, change=change, temp=12.5,
                             days=int((reference.change == change).sum()), **value))
    return save(pd.DataFrame(rows), 'adjusted_03_recent')


# Adjust counts for calendar and other weather, keeping  the temperature signal.
# Use the same nuisance level across the event window.
def remove_nuisance(result, design, data, reference, outcome):
    X0 = design_matrix(design, data, {'temp': REFERENCE})
    R0 = design_matrix(design, reference, {'temp': REFERENCE})
    beta = np.asarray(result.params)
    log_target = np.log(np.mean(np.exp(R0 @ beta)))
    factors = np.exp(log_target - X0 @ beta)
    return np.asarray(outcome) * factors, factors


# -------- 4: Departures during cold spells --------
def cold_spells(d):
    events = cold_events(d)
    windows = pd.DatetimeIndex([date + pd.Timedelta(days=k) for date in events for k in range(-3, 4)])
    reference = d[d.date.isin(windows)]
    rows = []
    rng = np.random.default_rng(401)
    selection = rng.integers(0, len(events), (2000, len(events)))
    for rider in ['member', 'casual']:
        model, design = fit(d, d[rider], f'{TEMP} + {NUISANCE}', name=f'cold_nuisance_{rider}')
        values, _ = remove_nuisance(model, design, d, reference, d[rider])
        q = d.assign(adjusted=values).set_index('date')
        matrix = np.asarray([[q.loc[date + pd.Timedelta(days=k), 'adjusted'] for k in range(-3, 4)] for date in events])
        bootstrap = matrix[selection].mean(axis=1)
        index = 100 * bootstrap / bootstrap[:, :1]  # each resample relative to its own day -3
        for j, k in enumerate(range(-3, 4)):
            lo, hi = np.quantile(bootstrap[:, j], [.025, .975])
            index_lo, index_hi = np.quantile(index[:, j], [.025, .975])
            dates = [date + pd.Timedelta(days=k) for date in events]
            rows.append(dict(rider=rider, k=k, estimate=matrix[:, j].mean(), lo=lo, hi=hi,
                             index=100 * matrix[:, j].mean() / matrix[:, 0].mean(), index_lo=index_lo, index_hi=index_hi,
                             events=len(events), temp=q.loc[dates, 'temp'].mean(),
                             observed=q.loc[dates, rider].mean()))
    return save(pd.DataFrame(rows), 'adjusted_04_events')


# -------- 5: Departure hours --------
def timing(d):
    h = load_hourly().groupby(['date', 'hour']).trips.sum().reset_index()
    h['hod'] = h.hour.dt.hour
    wide = h.pivot(index='date', columns='hod', values='trips').reindex(columns=range(24), fill_value=0).fillna(0)
    rows = []
    for label, mask in [('Weekdays', d.dow < 5), ('Weekends', d.dow >= 5)]:
        q = d[mask].copy()
        for hour in range(24):
            model, design = fit(q, wide.loc[q.date, hour], f'{TEMP} + {NUISANCE}', name=f'timing_{label}_{hour}')
            for temperature, name in [(2.5, 'Cold: 2.5 °C'), (17.5, 'Mild: 17.5 °C'), (27.5, 'Warm: 27.5 °C')]:
                value, _ = marginal(model, design, q, {'temp': temperature})
                rows.append(dict(day_type=label, temperature_group=name, temp=temperature, hod=hour,
                                 days=int((q.tbin == np.floor(temperature / 5) * 5).sum()), **value))
        print('Adjusted hourly profiles:', label, flush=True)
    result = pd.DataFrame(rows)
    result['hourly_share'] = 100 * result.estimate / result.groupby(['day_type', 'temperature_group']).estimate.transform('sum')
    return save(result, 'adjusted_05_timing')


# Predict typical distance or duration, with uncertainty grouped by day.
# The fixed-effect calculation includes the common level; exponentiating gives geometric means.
def log_level(yraw, Xraw, Xwithin, residual, inverse, beta, contrast, daycode, parameter_count):
    n = len(yraw)
    n_days = int(np.max(daycode)) + 1
    scores = np.zeros((n_days, Xwithin.shape[1]))
    np.add.at(scores, daycode, Xwithin * residual[:, None])
    level_score = np.bincount(daycode, weights=residual) / n
    influence = level_score + scores @ inverse @ contrast
    correction = n_days / (n_days - 1) * (n - 1) / (n - parameter_count)
    se = np.sqrt(correction * (influence @ influence))
    level = np.mean(yraw) + contrast @ beta
    estimate, lo, hi = np.exp([level, level - 1.96 * se, level + 1.96 * se])
    return dict(estimate=estimate, lo=lo, hi=hi)


# -------- 6: Distance and  duration --------
def journeys():
    d = pd.read_parquet(DATA / 'duration_sample.parquet')
    w = pd.read_parquet(DATA / 'weather.parquet')
    d['hour'] = d.started_at.dt.floor('h')
    d = d.merge(w[['time_local', 'temperature_2m', 'rain', 'snowfall', 'wind_speed_10m', 'wind_direction_10m']],
                left_on='hour', right_on='time_local', validate='many_to_one')
    d['temp'] = d.temperature_2m
    d['tbin'] = tbins(d.temp)
    d['ym'] = d.hour.dt.strftime('%Y-%m')
    d['hour_dow'] = d.hour.dt.hour.astype(str) + '_' + d.hour.dt.day_of_week.astype(str)
    d['route'] = d.skey.astype(str) + ' → ' + d.ekey.astype(str)
    d['headwind'] = d.wind_speed_10m * np.cos(np.radians(d.bear - d.wind_direction_10m))
    from pandas.tseries.holiday import USFederalHolidayCalendar
    d['holiday'] = d.date.isin(USFederalHolidayCalendar().holidays('2021-01-01', '2025-06-01')).astype(int)
    d = features(d)
    for outcome, spatial in [('distance', 'skey'), ('duration', 'route')]:
        rows = []
        for bike in ['classic', 'ebike']:
            q = d[d.bike == bike].copy()
            support = q.groupby(spatial).agg(n=('dur_s', 'size'), days=('date', 'nunique'))
            eligible = support.index[(support.n >= 30) & (support.days >= 10)]
            q = q[q[spatial].isin(eligible)].copy()
            support = q.groupby('tbin').agg(n=('dur_s', 'size'), days=('date', 'nunique'))
            bins = support.index[(support.n >= 500) & (support.days >= 20)].tolist()
            assert 15 in bins
            nuisance = [np.log1p(q.rain), np.log1p(q.snowfall), q.wind_speed_10m, q.daylight, q.holiday]
            # Direction is partly chosen with the destination, so only control
            # headwind in the within-route duration model, not distance choice.
            if outcome == 'duration':
                nuisance.append(q.headwind)
            Xraw = np.column_stack([q[f's{i}'] for i in range(7)] + nuisance)
            yraw = np.log(q.km.to_numpy() if outcome == 'distance' else q.dur_s.to_numpy() / 60)
            groups = [q[spatial], q.ym, q.hour_dow, q.rider]
            Z, _ = absorb(np.column_stack([yraw, Xraw]), groups)
            y, X = Z[:, 0], Z[:, 1:]
            assert np.linalg.matrix_rank(X) == X.shape[1]
            inv = np.linalg.inv(X.T @ X)
            beta = inv @ X.T @ y
            residual = y - X @ beta
            daycode, _ = pd.factorize(q.date)
            k = X.shape[1] + sum(g.nunique() - 1 for g in groups) + 1
            for b in bins:
                temperature = float(q.loc[q.tbin == b, 'temp'].median()) if b in [-15, 30] else b + 2.5
                point = features(q.iloc[[0]].assign(temp=temperature))
                contrast = np.zeros(X.shape[1])
                contrast[:7] = point[[f's{i}' for i in range(7)]].to_numpy()[0] - Xraw[:, :7].mean(axis=0)
                value = log_level(yraw, Xraw, X, residual, inv, beta, contrast, daycode, k)
                rows.append(dict(bike=bike, tbin=int(b), temp=temperature,
                                 trips=int(support.loc[b, 'n']), days=int(support.loc[b, 'days']), **value))
            print('Adjusted journey:', outcome, bike, len(q), 'trips', flush=True)
        save(pd.DataFrame(rows), 'adjusted_06_' + outcome)


# -------- Observed comparison --------

# Raw daily averages for the  grey comparison points in figure 1.
def observed_demand(d):
    daily = d.melt(id_vars=['date', 'tbin'], value_vars=['member', 'casual'],
                   var_name='rider', value_name='trips')
    demand = daily.groupby(['rider', 'tbin']).agg(
        trips=('trips', 'mean'), days=('date', 'nunique')).reset_index()
    return save(demand[demand.days >= 20], 'observed_01_demand')


# Week-of-year averages over 2021–2024 for the seasonal path, smoothed over three weeks (December wraps into January).
def observed_loop(d):
    q = d[d.year <= 2024].copy()
    q['woy'] = ((q.date.dt.day_of_year - 1) // 7).clip(upper=51)
    w = q.groupby('woy').agg(temp=('temp', 'mean'), member=('member', 'mean'), casual=('casual', 'mean'),
                             month=('date', lambda s: s.dt.month.mode()[0]))
    for c in ['temp', 'member', 'casual']:
        w[c] = pd.concat([w[c].iloc[-1:], w[c], w[c].iloc[:1]]).rolling(3, center=True).mean().iloc[1:-1].to_numpy()
    return save(w.reset_index(), 'observed_03_loop')


# -------- Figures --------

BLUE = plots.MEMBER
ORANGE = plots.CASUAL
PURPLE = plots.EBIKE
GREEN = plots.PAL['aqua']
INK = plots.PAL['ink']
GREY = plots.PAL['ink2']
RIDERS = {'member': (BLUE, 'o', 'Members'), 'casual': (ORANGE, 's', 'Casual riders')}
BIKES = {'classic': (BLUE, 'o', 'Classic'), 'ebike': (PURPLE, 's', 'Electric')}

# Use the same fonts and colours across the six figures.
def style():
    plots.style()
    k = plots.SCALE if plots.SCALE == 1 else plots.SCALE * 1.4  # these figures are about twice as wide as the others
    plt.rcParams.update({'font.size': 11 * k, 'axes.titlesize': 12 * k, 'axes.labelsize': 11 * k, 'legend.fontsize': 9 * k, 'axes.titleweight': 'normal',
                         'axes.grid': False, 'axes.facecolor': 'white', 'savefig.facecolor': 'white'})

def read(name):
    return pd.read_csv(OUT / f'{name}.csv')

def frame(ax, counts=False):
    ax.grid(axis='y', color=plots.PAL['rule'], lw=.7)
    ax.tick_params(length=0, pad=7)
    if counts:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f'{x:,.0f}'))

def header(fig, kicker, title, subtitle):
    if not plots.HEADLINES:
        return
    fig.text(.07, .97, kicker.upper(), fontsize=10, fontweight='bold', color=BLUE, va='top')
    fig.text(.07, .925, title, fontsize=18, fontweight='bold', va='top')
    fig.text(.07, .867, subtitle, fontsize=10.5, color=GREY, va='top')

# Add the figure notes and save copies for the report.
def finish(fig, name, footer):
    if plots.HEADLINES:
        fig.text(.07, .025, footer, fontsize=8.3, color=GREY, va='bottom')
    folder = OUT.parent / 'figures'
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ['png', 'svg', 'pdf']:
        fig.savefig(folder / f'{name}.{ext}', dpi=180, bbox_inches='tight')
    return fig


def temperature_axis(ax):
    ax.set_xlabel('Daytime mean temperature (°C)')
    ax.set_xticks([-10, 0, 10, 20, 30])
    ax.set_ylim(bottom=0)
    frame(ax)

# Draw a fitted curve with its confidence interval.
def curve(ax, q, colour, marker, label, ls='-', x='temp', band=True):
    q = q.sort_values(x)
    ax.plot(q[x], q.estimate, color=colour, marker=marker, ms=4.5, lw=2, label=label, ls=ls)
    if band:
        ax.fill_between(q[x], q.lo, q.hi, color=colour, alpha=.13, linewidth=0)

# 1: Demand at each temperature, other conditions held the same
def figure1():
    style()
    d = read('adjusted_01_demand')
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.8))
    fig.subplots_adjust(left=.08, right=.97, bottom=.22, top=.76, wspace=.27)
    header(fig, '01 / Temperature and demand', 'How many trips at each temperature, all else equal?',
           'Season, daylight and other weather held the same at every temperature • shading: 95% interval')
    for ax, (rider, (col, marker, label)) in zip(axes, RIDERS.items()):
        curve(ax, d[d.rider == rider], col, marker, label)
        temperature_axis(ax)
        frame(ax, True)
        ax.set_ylabel('Trips per day')
        ax.set_title(label)

    return finish(fig, '01_temperature_demand', 'Same calendar and other-weather distribution at every temperature; year–month, weekday, holidays and day length adjusted.\nPoisson model with a smooth temperature response; week-clustered 95% CI. Shown temperatures have ≥20 supporting days. Associations, not causal effects.')

# 2: Classic/electric departures and electric share
def figure2():
    style()
    rates = read('adjusted_02_rates')
    shares = read('adjusted_02_share')
    fig, axes = plt.subplots(1, 3, figsize=(14, 6.8))
    fig.subplots_adjust(left=.065, right=.98, bottom=.23, top=.76, wspace=.35)
    header(fig, '02 / Bike choice', 'Does assistance become more attractive in the cold or heat?',
           'Departures and electric share at each temperature, with season, daylight and other weather held the same')
    for ax, rider in zip(axes[:2], ['member', 'casual']):
        for bike, (col, marker, label) in BIKES.items():
            curve(ax, rates[(rates.rider == rider) & (rates.bike == bike)], col, marker, label, ls='-' if bike == 'classic' else '--')
        temperature_axis(ax)
        frame(ax, True)
        ax.set_ylabel('Departures per day')
        ax.set_title(RIDERS[rider][2])
        ax.legend(frameon=False)
    for rider, (col, marker, label) in RIDERS.items():
        curve(axes[2], shares[shares.rider == rider], col, marker, label, ls='-' if rider == 'member' else '--')
    temperature_axis(axes[2])
    axes[2].set_ylim(0, 100)
    axes[2].set_title('Electric share')
    axes[2].set_ylabel('E-bike share (%)')
    axes[2].legend(frameon=False)

    return finish(fig, '02_electric_share_and_volumes', 'Docking-station departures between 06:00 and 23:59, modelled by day; temperature is the daytime mean. Shading: week-clustered 95% CI.\nCalendar effects account for broad fleet changes, but station-level availability is unobserved. A higher share does not prove a freely chosen switch.')

# 3: Spring versus autumn, then the previous week (seasons=False: the previous-week panel alone)
def figure3(seasons=True):
    style()
    recent = read('adjusted_03_recent')
    if not seasons:
        fig, ax = plt.subplots(figsize=(12.5, 5.6))  # as wide as the others, so the type matches
        fig.subplots_adjust(left=.1, right=.98, bottom=.2, top=.88)
    else:
        seasonal = read('adjusted_03_seasons')
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 7))
        fig.subplots_adjust(left=.065, right=.98, bottom=.25, top=.76, wspace=.35)
        header(fig, '03 / Temperature context', 'Does the response to temperature depend on recent experience?',
               'Season-specific temperature responses, then a comparison at exactly 12.5 °C • other conditions held comparable')
        for ax, rider in zip(axes[:2], ['member', 'casual']):
            for season, col, marker, ls in [('spring', GREEN, 'o', '-'), ('autumn', ORANGE, 's', '--')]:
                curve(ax, seasonal[(seasonal.rider == rider) & (seasonal.season == season)], col, marker, season.capitalize(), ls)
            ax.axvline(17.5, color=GREY, ls=':', lw=.8)
            temperature_axis(ax)
            ax.set_xticks([5, 10, 15, 20])
            frame(ax, True)
            ax.set_title(RIDERS[rider][2])
            ax.set_ylabel('Trips per day')
            ax.legend(frameon=False)
        ax = axes[2]
    order = ['cooler', 'similar', 'warmer']
    for i, (rider, (col, marker, label)) in enumerate(RIDERS.items()):
        q = recent[recent.rider == rider].set_index('change').reindex(order)
        error = np.array([q.estimate - q.lo, q.hi - q.estimate])
        ax.bar(np.arange(3) + (i - .5) * .35, q.estimate, width=.32, color=col, label=label, yerr=error, capsize=3, error_kw={'lw': 1, 'ecolor': INK})
    ax.set_xticks(range(3), ['Cooler', 'Similar', 'Warmer'])
    ax.set_xlabel('Today compared with the previous week')
    ax.set_ylabel('Trips per day')
    ax.set_title('Today is 12.5 °C')
    frame(ax, True)
    ax.set_ylim(0, recent.hi.max() * 1.27)
    ax.legend(frameon=False, loc='upper right')

    return finish(fig, '03_season_and_recent_context' if seasons else '03_recent_context', 'Season panels: month-level demand removed; both curves share the same 17.5 °C anchor by construction. Compare shapes, not overall seasonal usage.\nRecent context: cooler / warmer means >2 °C below / above the preceding 7-day mean; same current temperature and calendar distribution in all bars.\nYear–month, weekday, holidays, daylight, rain, snow and wind adjusted; 95% CI. These patterns cannot establish individual acclimatization.')

# 3b: The observed path through the year, week by week
def figure_loop():
    style()
    w = read('observed_03_loop')
    colour = np.select([w.month.between(3, 5), w.month.between(9, 11)], [GREEN, ORANGE], plots.PAL['ink3'])
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.8))
    fig.subplots_adjust(left=.08, right=.97, bottom=.22, top=.76, wspace=.27)
    header(fig, '03 / Temperature context', 'Does riding come back the way it left?',
           'Weekly averages of an average year, 2021–2024, smoothed over three weeks • not adjusted')
    for ax, rider in zip(axes, ['member', 'casual']):
        x, y = w.temp.to_numpy(), w[rider].to_numpy()
        for i in range(len(w)):
            j = (i + 1) % len(w)
            ax.plot(x[[i, j]], y[[i, j]], color=colour[i], lw=2.5, solid_capstyle='round')
        ax.scatter(x, y, s=16, color=colour, zorder=3, edgecolor='white', linewidth=.5)
        for i in (17, 42):  # direction of travel, mid-spring and mid-autumn
            ax.annotate('', xy=(x[i + 1], y[i + 1]), xytext=(x[i], y[i]), zorder=4,
                        arrowprops=dict(arrowstyle='-|>', color=colour[i], lw=0, mutation_scale=24))
        for i, label, offset in [(13, 'Apr', (10, -22)), (39, 'Oct', (-48, 10))]:
            ax.annotate(label, (x[i], y[i]), xytext=offset, textcoords='offset points', color=GREY)
        ax.set_xticks([0, 10, 20])
        ax.set_ylim(bottom=0)
        ax.set_xlabel('Weekly mean daytime temperature (°C)')
        frame(ax, True)
        ax.set_title(RIDERS[rider][2])
        ax.set_ylabel('Trips per day')
    axes[1].plot([], [], color=GREEN, lw=2.5, label='Spring (Mar–May)')
    axes[1].plot([], [], color=ORANGE, lw=2.5, label='Autumn (Sep–Nov)')
    axes[1].legend(frameon=False, loc='upper left')

    return finish(fig, '03b_seasonal_loop', 'Each point is a week of the year: mean daytime temperature and trips per day, averaged over 2021–2024 and smoothed over three weeks.\nObserved averages, not adjusted: the calendar (school year, holidays, tourism) and the rest of the weather move with the season too.')


# 4: Departures and temperature around the start of a cold spell (indexed=True: one panel, day -3 = 100, for the story)
def figure4(indexed=False):
    style()
    d = read('adjusted_04_events')
    n = int(d.events.iloc[0])
    if indexed:
        return figure4_indexed(d)
    fig, (ax, b) = plt.subplots(2, 1, figsize=(11.8, 7.6), sharex=True, gridspec_kw={'height_ratios': [2.2, 1]})
    fig.subplots_adjust(left=.1, right=.96, bottom=.19, top=.76, hspace=.18)
    header(fig, '04 / Sustained cold', 'Does adjusted demand recover while the cold persists?',
           f'{n} cold spells • calendar and other weather corrected; the temperature variation is retained')
    for rider, (col, marker, label) in RIDERS.items():
        curve(ax, d[d.rider == rider], col, marker, label, ls='-' if rider == 'member' else '--', x='k')
    q = d[d.rider == 'member'].sort_values('k')
    b.plot(q.k, q.temp, color=INK, marker='o')
    b.axhline(5, color=GREY, ls=':', label='Cold threshold: 5 °C')
    b.legend(frameon=False)
    ax.set_ylim(bottom=0)
    frame(ax, True)
    ax.legend(frameon=False)
    ax.set_ylabel('Adjusted trips per day')
    b.set_ylabel('Mean temperature (°C)')
    b.set_xlabel('Days relative to the first cold day')
    b.set_xticks(range(-3, 4))
    frame(b)
    for panel in [ax, b]:
        panel.axvline(0, color=GREY, ls='--', lw=.8)
        panel.axvspan(0, 3, color=BLUE, alpha=.04)

    return finish(fig, '04_cold_spell_adaptation', 'Observed counts are rescaled to the same calendar, daylight and other-weather mix; temperature and unexplained variation remain. Day 0 is not zeroed.\nShading: 95% episode-bootstrap intervals, conditional on the fitted adjustment model. Only nine episodes; this does not isolate an adaptation effect.')

def figure4_indexed(d):
    fig, ax = plt.subplots(figsize=(12.5, 6.2))
    fig.subplots_adjust(left=.1, right=.86, bottom=.24, top=.95)
    ax.axvspan(-.5, 3.4, color=BLUE, alpha=.05, lw=0)
    ax.text(1.45, 122, 'cold days (≤ 5 °C)', ha='center', color=GREY)
    ax.axhline(100, color=GREY, lw=.8, ls=':')
    for rider, (col, marker, label) in RIDERS.items():
        q = d[d.rider == rider].sort_values('k')
        ax.fill_between(q.k, q.index_lo, q.index_hi, color=col, alpha=.1, lw=0)
        ax.plot(q.k, q['index'], color=col, marker=marker, lw=2.5, ms=7)
        ax.text(3.15, q['index'].iloc[-1], f"{label}\n{q['index'].iloc[-1] - 100:+.0f}%".replace('-', '−'),
                color=col, va='center', fontweight='bold')
    m = d[d.rider == 'member'].sort_values('k')
    ax.set_xticks(range(-3, 4), [f'{k:+d}\n{t:.0f} °C'.replace('+0', '0').replace('-', '−') for k, t in zip(m.k.astype(int), m.temp)])
    ax.set_xlim(-3.3, 3.4)
    ax.set_ylim(min(40, d.index_lo.min() - 5), max(130, d.index_hi.max() + 5))
    ax.set_ylabel('Trips per day (day −3 = 100)')
    ax.set_xlabel('Days from the first cold day, with the mean temperature')
    frame(ax)
    return finish(fig, '04_cold_spell_indexed', 'Each line relative to its own day −3; calendar and other weather corrected, temperature retained. Shading: 95% episode-bootstrap intervals.')


# 5: Hourly volumes and shares of daily departures
def figure5():
    style()
    d = read('adjusted_05_timing')
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True, gridspec_kw={'height_ratios': [1.45, 1]})
    fig.subplots_adjust(left=.085, right=.97, bottom=.17, top=.79, wspace=.25, hspace=.2)
    header(fig, '05 / Daily rhythm', 'Does temperature change both trip volume and departure timing?',
           'Same calendar and other weather within each day type • lower panels separate timing from total demand')
    groups = [('Cold: 2.5 °C', BLUE, 'o', '-'), ('Mild: 17.5 °C', GREY, 's', '--'), ('Warm: 27.5 °C', ORANGE, '^', '-.')]
    for column, day_type in enumerate(['Weekdays', 'Weekends']):
        upper, lower = axes[:, column]
        for group, col, marker, ls in groups:
            q = d[(d.day_type == day_type) & (d.temperature_group == group)].sort_values('hod')
            upper.plot(q.hod, q.estimate, color=col, marker=marker, markevery=3, ms=4, ls=ls, lw=2, label=group)
            upper.fill_between(q.hod, q.lo, q.hi, color=col, alpha=.09)
            lower.plot(q.hod, q.hourly_share, color=col, marker=marker, markevery=3, ms=4, ls=ls, lw=2)
        upper.set_ylabel('Trips in this hour')
        upper.set_title(day_type)
        upper.legend(frameon=False)
        lower.set_ylabel('Share of the day (%)')
        lower.set_xlabel('Departure hour')
        lower.set_xticks(range(0, 24, 3), [f'{i}h' for i in range(0, 24, 3)])
        for panel in [upper, lower]:
            panel.set_ylim(bottom=0)
            frame(panel, panel is upper)

    return finish(fig, '05_departure_timing', 'Separate hourly Poisson models adjust year–month, weekday, holidays, daylight, rain, snow and wind. Temperature is the daytime mean.\nUpper shading: pointwise week-clustered 95% CI. Lower curves sum to 100% within each scenario; they do not track individual riders rescheduling trips.')

# 6: Typical distance and  duration on comparable trips
def figure6():
    style()
    distance = read('adjusted_06_distance')
    duration = read('adjusted_06_duration')
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 7))
    fig.subplots_adjust(left=.08, right=.97, bottom=.24, top=.76, wspace=.28)
    header(fig, '06 / Journey', 'Shorter journeys, or shorter times on comparable routes?',
           'Adjusted distance in kilometres and typical duration in minutes • shaded bands show 95% uncertainty')
    for ax, d, kind in zip(axes, [distance, duration], ['distance', 'duration']):
        for bike, (col, marker, label) in BIKES.items():
            curve(ax, d[d.bike == bike], col, marker, label, ls='-' if bike == 'classic' else '--')
        temperature_axis(ax)
        ax.legend(frameon=False)
    axes[0].set_title('Similar stations and riders')
    axes[0].set_ylabel('Typical distance (km)')
    axes[1].set_title('Same route, similar conditions')
    axes[1].set_ylabel('Typical ride duration (minutes)')
    for ax in axes:
        ax.set_xlabel('Temperature at departure (°C)')

    return finish(fig, '06_distance_and_duration', 'Geometric means from the 10% sample of eligible 1–10 km trips; year–month, hour × weekday, holidays, daylight, rider type and other weather adjusted.\nLeft: origin-station effects, straight-line distance. Right: directed-route effects and headwind. Shading: date-clustered 95% CI.\nSupport restrictions differ between models; these are neither all-trip averages nor measures of pedalling speed.')


# -------- Conclusions for the notebook --------

def table(name):
    return pd.read_csv(OUT / f'{name}.csv')


def row(name, **filters):
    d = table(name)
    for key, value in filters.items():
        d = d[d[key] == value]
    assert len(d) == 1, (name, filters, len(d))
    return d.iloc[0]


def section1():
    values = {r: {b: row('adjusted_01_demand', rider=r, tbin=b).estimate for b in [-5, 15, 20, 25]}
            for r in ['member', 'casual']}
    member = values['member']
    casual = values['casual']
    member_drop = 100 * (1 - member[-5] / member[15])
    casual_drop = 100 * (1 - casual[-5] / casual[15])
    member_warm = 100 * (member[25] / member[20] - 1)
    casual_warm = 100 * (casual[25] / casual[20] - 1)
    return f'''### Conclusion — cycling increases with temperature, then starts to level off
**Cold conditions are associated with much lower demand, even after adjusting for calendar patterns and other weather.**
For both rider groups, expected trips rise strongly from freezing to mild temperatures. The curves then flatten above
roughly 20 °C, suggesting diminishing increases in demand at the warm end of the range, particularly among members.

The cold-weather reduction is proportionally larger for casual riders. At −2.5 °C, expected departures are about
**{member_drop:.0f}% lower for members** and **{casual_drop:.0f}% lower for casual riders** than at 17.5 °C.
For members, this corresponds to approximately **{member[-5]:,.0f} versus {member[15]:,.0f} trips per day**.
This suggests that casual use is more weather-sensitive; members' use is relatively more resilient to cold.

Between 22.5 and 27.5 °C, the increase is only **{member_warm:.1f}% for members** and **{casual_warm:.1f}% for casual riders**.
Thus the pattern is a strong rise followed by a flatter response, rather than continued equally rapid growth.

These estimates suggest a plateau, **not an established heat-related decline or an optimal cycling temperature**.
The daily-temperature figure stops at 27.5 °C, and the adjusted association does not establish causality.'''


def section2():
    cold = row('adjusted_02_share', rider='member', tbin=-5).estimate
    mild = row('adjusted_02_share', rider='member', tbin=15).estimate
    hot = row('adjusted_02_share', rider='member', tbin=25).estimate
    ec = row('adjusted_02_rates', rider='member', bike='ebike', tbin=-5).estimate
    em = row('adjusted_02_rates', rider='member', bike='ebike', tbin=15).estimate
    casual_cold = row('adjusted_02_share', rider='casual', tbin=-5).estimate
    casual_mild = row('adjusted_02_share', rider='casual', tbin=15).estimate
    return f'''### Conclusion — e-bikes retain a larger share in the cold, despite fewer electric trips
**Cold weather is associated with lower use of both bike types, but the reduction is proportionally stronger for classic bikes.**
As conditions become milder, classic departures grow faster, so the electric share generally falls. E-bikes therefore
retain a larger proportion of a smaller pool of trips in the cold; a higher share does not mean more electric journeys.

For members, the electric share is **{cold:.1f}% at −2.5 °C**, compared with **{mild:.1f}% at 17.5 °C**.
Yet expected electric departures are only **{ec:,.0f} per day** in the colder scenario versus **{em:,.0f}** in the mild one.
Casual riders show the same contrast, with electric shares of **{casual_cold:.1f}% and {casual_mild:.1f}%**, respectively.
The cold-end share is not strictly monotonic, so progressively colder conditions do not always imply a larger electric share.

**The proposed rebound in electric share during hot weather that we thought about is not visible in this temperature range.**
At 27.5 °C, member electric share is **{hot:.1f}%**, still below its mild-weather level; both groups' curves remain low
at the warm end. The figure therefore supports greater relative use of e-bikes in cold conditions, rather than a
U-shaped preference for assistance at both temperature extremes.

Station-level bike availability is unobserved, so these patterns cannot establish that riders freely switched bike types
or preferred assistance specifically because of the temperature.'''


def section3():
    drops = {}
    for rider in ['member', 'casual']:
        for season in ['spring', 'autumn']:
            cold = row('adjusted_03_seasons', rider=rider, season=season, tbin=5).estimate
            mild = row('adjusted_03_seasons', rider=rider, season=season, tbin=15).estimate
            drops[rider, season] = 100 * (1 - cold / mild)
    cooler = row('adjusted_03_recent', rider='member', change='cooler').estimate
    warmer = row('adjusted_03_recent', rider='member', change='warmer').estimate
    gap = 100 * (cooler / warmer - 1)
    return f'''### Conclusion — temperature context matters, but the pattern is not simple habituation
**The seasonal curves suggest a stronger reduction in casual use as temperature falls in spring than in autumn.**
Moving from the common 17.5 °C anchor to 7.5 °C, casual demand falls by about
**{drops['casual','spring']:.0f}% in spring**, compared with **{drops['casual','autumn']:.0f}% in autumn**.
The corresponding member reductions are closer: **{drops['member','spring']:.0f}% and {drops['member','autumn']:.0f}%**.
This pattern does not support the simple idea that, after winter, cyclists must necessarily be less sensitive to cold.
Above the anchor, the fitted spring response also rises more steeply, especially for casual riders.

**The preceding week's temperature is associated with a smaller, but visible, difference at the same current temperature.**
At exactly 12.5 °C, expected member departures are **{cooler:,.0f} after a warmer preceding week** (the “Cooler” bar),
versus **{warmer:,.0f} after a colder preceding week** (the “Warmer” bar), a difference of about **{gap:.1f}%**.
The same ordering appears for casual riders. A mild day following warmer conditions is therefore not the least-used
scenario in this model. This is compatible with cycling activity persisting after a warm period, but does not establish
that mechanism.

The seasonal curves share their 17.5 °C level by construction: they compare **temperature-response shapes**, not total
spring and autumn usage. The overall conclusion is that context is associated with the response, **not that individual
cyclists have been shown to acclimatize**; rider composition and unmeasured conditions may also explain these differences.'''


def section4():
    d = table('adjusted_04_events')
    member = d[d.rider == 'member'].set_index('k')
    casual = d[d.rider == 'casual'].set_index('k')
    member_drop = 100 * (1 - member.loc[0, 'estimate'] / member.loc[-3, 'estimate'])
    casual_drop = 100 * (1 - casual.loc[0, 'estimate'] / casual.loc[-3, 'estimate'])
    rebound = 100 * (member.loc[3, 'estimate'] / member.loc[0, 'estimate'] - 1)
    return f'''### Conclusion — demand falls as the cold arrives and remains depressed
**The main pattern is a sustained reduction in cycling, rather than a rapid return to pre-spell demand.**
Between day −3 and the first cold day, adjusted departures fall by about **{member_drop:.0f}% for members** and
**{casual_drop:.0f}% for casual riders**. The temperature panel shows the accompanying cooling; this signal has been
retained while calendar and other measured weather effects are adjusted.

Members show a small rebound after day +1, but it is limited: by day +3, expected adjusted counts are only
**{rebound:.1f}% above day 0**, and still well below their pre-spell level.
The member sequence runs from roughly **{member.loc[-3,'estimate']:,.0f} trips at day −3** to
**{member.loc[0,'estimate']:,.0f} at day 0** and **{member.loc[3,'estimate']:,.0f} at day +3**.
Casual departures remain below their day-0 level, with no comparable sustained rebound.

**These three days of continued cold do not provide clear evidence of rapid adaptation.**
The small member recovery is compatible with partial adjustment, but could also reflect ordinary variation;
the figure cannot distinguish this from the effects of temperature continuing to change.

There are only **{int(d.events.iloc[0])} episodes**, with wide bootstrap bands that hold the nuisance model fixed.
The absence of a marked recovery here does not rule out adaptation over a longer period.'''


def section5():
    d = table('adjusted_05_timing')
    midday = d[d.hod.between(12, 15)].groupby(['day_type', 'temp']).hourly_share.sum()
    morning = d[(d.day_type == 'Weekdays') & (d.hod == 8)].set_index('temp').hourly_share
    return f'''### Conclusion — temperature changes volumes more clearly than it shifts departure times
**Warmer scenarios bring more trips across most hours, while the main daily rhythm remains recognizable.**
Weekdays retain morning and late-afternoon peaks, and weekends retain a broad midday/afternoon peak.
The similarity of the mild and warm percentage profiles shows that much of the increase concerns total demand,
rather than a large redistribution of departures to different hours.

**The figure does not show a pronounced shift away from midday at 27.5 °C.**
On weekdays, 12:00–15:59 accounts for **{midday.loc['Weekdays',27.5]:.1f}%** of expected daily trips in the warm scenario,
versus **{midday.loc['Weekdays',17.5]:.1f}%** in the mild one. On weekends, the corresponding shares are
**{midday.loc['Weekends',27.5]:.1f}% and {midday.loc['Weekends',17.5]:.1f}%**.
These small differences offer little descriptive support for a major move to cooler hours within the range studied.

Cold weekdays show a more noticeable change in composition: the 08:00 hour accounts for **{morning.loc[2.5]:.1f}%**
of departures at 2.5 °C, compared with **{morning.loc[27.5]:.1f}%** at 27.5 °C, even though its absolute trip count is lower.
This is compatible with a larger proportion of schedule-bound trips in cold weather, but trip purposes are not observed.

These scenarios use **daytime mean temperature**, so they do not test avoidance of a particular hour's heat.
They also compare aggregate profiles, not individual riders rescheduling the same trip.'''


def section6():
    distance = {b: row('adjusted_06_distance', bike='classic', tbin=b).estimate for b in [-5, 15, 20, 30]}
    duration = {b: row('adjusted_06_duration', bike='classic', tbin=b).estimate for b in [-15, -5, 0, 15, 25]}
    growth = 100 * (distance[15] / distance[-5] - 1)
    seconds = 60 * (duration[15] - duration[-5])
    return f'''### Conclusion — warmer conditions are associated with longer journeys, but only modest time changes on the same route
**Typical trip distance rises from cold to mild and warm conditions for both bike types, before levelling off and
turning slightly downward at the hottest plotted temperatures.** For classic bikes, adjusted typical distance grows
from **{distance[-5]:.2f} km at −2.5 °C** to **{distance[15]:.2f} km at 17.5 °C**, an increase of about **{growth:.0f}%**.
It reaches **{distance[20]:.2f} km at 22.5 °C**, then eases to **{distance[30]:.2f} km** in the hottest displayed band.
The pattern is consistent with shorter journeys being more common in cold conditions, even after comparing similar
departure stations and rider types.

**Duration on the same directed route tells a different, subtler story.** For classic bikes, the change from −2.5 to
17.5 °C is only about **{seconds:.0f} seconds**: **{duration[-5]:.2f} versus {duration[15]:.2f} minutes**.
The curve is shallow and non-monotonic, with shorter times in cool conditions, slightly longer times when warm, and
longer times again in the deepest cold. For example, typical duration is **{duration[0]:.2f} minutes at 2.5 °C**,
**{duration[25]:.2f} at 27.5 °C**, and **{duration[-15]:.2f} in the coldest displayed classic-bike band**.
The electric-bike curve shows a similar broad pattern over its supported range.

The practical conclusion is that **shorter cold-weather journeys should not automatically be interpreted as faster
cycling**. The distance comparison varies destinations, whereas the duration comparison holds the route fixed;
their different patterns make that distinction important.

These typical values are geometric means for eligible sampled **1–10 km** trips. They do not describe every Divvy trip
or measure pedalling speed, and the curves alone do not establish why riders choose shorter or longer journeys.'''
