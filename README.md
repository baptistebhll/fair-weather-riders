# Fair-weather riders: what Chicago's weather does to a Divvy ride

## Abstract
We study how the weather changes the way people use Divvy, Chicago's bike-share system. We use all Divvy trips from
January 2021 to May 2025, the period with a single station-ID system, hourly and minute-level weather, and city-wide
Uber/Lyft counts. When rain starts, do riders give up, and do they take a car instead? Do cold and rain push riders onto
e-bikes? How much does a headwind slow a ride, and does a tailwind give the time back? To separate weather from season,
each analysis compares like with like: the same storm minute by minute, the same route in the same hour, the same
station in the same month. The analyses cover the whole network; the data story will use one real route, Theater on the
Lake to Navy Pier, as a running example, and end with an interactive forecast where readers set the weather and see what
happens to their ride.

## Research questions
Guiding question: *will you take a Divvy today?*
1. **Rain and ride-hail.** When rain starts, how much do Divvy trips fall, and do Uber/Lyft trips rise at the same time?
2. **Headwind and tailwind.** How much does a headwind lengthen a ride, and does a tailwind give the time back?
3. **Classic or electric.** Do cold and rain push riders onto e-bikes?

## Proposed additional datasets
| Dataset | What we use it for | Access | Size, format |
|---|---|---|---|
| Open-Meteo archive (ERA5), Loop grid point | Hourly temperature, rain, snow and wind. Wind direction and a trip's bearing give its headwind (RQ2); weather bins for RQ3. | free API | hourly, 2021–2025, JSON |
| IEM 1-minute rain gauges, Midway and O'Hare | Measured rain, minute by minute, to time a storm (RQ1). | free download | one CSV per station and month (120 MB) |
| Chicago ride-hail trips (TNP) | Uber and Lyft trips, to see whether riders lost to rain take cars (RQ1). The portal counts them per 15 minutes for us. | Data Portal, Socrata API | counts per 15 minutes, under 1 MB |

Ride-hail counts cover April–June 2024 for now. `data/README.md` has the commands for every source.

## Methods
**P2 (done).** Divvy's file listing stops at November 2024, so we download the later months by name. We keep January 2021
to May 2025, when one ID is one station, merge the monthly files into one trip table, and build a station table with
coordinates, public racks and test stations. Trips must last 60 s to 24 h.

**First estimates.** Each one compares like with like and gives 95% confidence intervals.
- **RQ1, event study.** A rain onset is the first wet minute at Midway or O'Hare after two dry hours. We compare Divvy
  and ride-hail counts with dry days at the same clock time, average over storms and bootstrap the intervals.
- **RQ2, within-route regression.** Headwind = wind speed × cos(trip bearing − wind direction). Log ride time on
  headwind with station-pair and date-hour fixed effects, one model per year, pooled by inverse variance, with a placebo
  that uses next week's wind.
- **RQ3, choice regression.** E-bike share of departures on hourly weather bins, with station × hour and month fixed
  effects.

**First results** (notebook section 7). One to two hours into a rain, Divvy trips are down 46% (48 storms) and ride-hail
is up 9% (17 storms). A headwind adds 0.46% to members' ride time per m/s, and a tailwind takes about the same off. At −5
to 0 °C, members' e-bike share is 5.4 points higher.

**Planned for P3.** More ride-hail storms, e-bike choice only where both bike types were on the rack, wind route by route,
one daily model of all weather effects, and the interactive forecast.

## Proposed timeline
| Week | Milestone |
|---|---|
| 9–15 Nov | Add ride-hail seasons; daily weather model |
| 16–22 Nov | Robustness per question |
| 23–29 Nov | Final figures; forecast prototype |
| 30 Nov–6 Dec | Story text and website (Jekyll, GitHub Pages) |
| 7–13 Dec | Review, accessibility pass, notebook clean-up |
| 14–18 Dec | Final checks, contributions; P3 due 18 Dec |

## Organisation within the team
We split the work into five parts, one per person. Each research question has an owner who runs its analysis, writes
its notebook section and, for P3, its chapter of the story.

| Part | What it covers |
|---|---|
| Data pipeline and notebook | Divvy download and cleaning, the station table, shared tables and figures, the results notebook |
| RQ1 rain and ride-hail | Rain gauges and onsets, ride-hail counts, the event study |
| RQ2 wind | Weather series, trip distance and bearing, fixed-effects tools, the ride-time model |
| RQ3 e-bikes | Bike-type checks, the e-bike choice model |
| Story and website | Daily trips and weather panel, the story text and the website |

Internal milestones: data and notebook frozen 22 Nov; figures 29 Nov; story draft 6 Dec.

## Reproduce
Python 3.12: `pip install -r pip_requirements.txt`, then `bash src/scripts/run_all.sh` (add `analyses` to rerun only the
three questions), then run `results.ipynb`. Details are in `data/README.md`.

<sub>We used AI assistants to organise and rephrase this README and to help with data manipulation techniques. We also
brainstormed with them extensively, as a sounding board rather than a source of finished ideas: every idea we kept was
substantially reshaped by the team through many rounds of our own feedback.</sub>
