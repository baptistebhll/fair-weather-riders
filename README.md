# Fair-weather riders: what Chicago's rain, wind and cold do to a Divvy ride

## Abstract
Chicago calls itself the Windy City, and its bike-share riders feel every gust and shower. Using 57 million Divvy trips
(2013–2026) joined to hourly and minute-level weather and to the city's ride-hail records, we follow one ride from the
dock to the destination and ask what the weather decides along the way. Does rain send riders home, and do they
reappear as Uber and Lyft passengers? Do cold and rain push riders onto e-bikes? How much does a headwind cost, and
does a tailwind give it back? Each step compares like with like: the same route in the same
hour, the same storm minute by minute. The story follows one real route (Theater on the Lake to Navy Pier, the busiest
Divvy route over 2 km) and ends with an interactive forecast: readers set the weather and see their ride.

## Research questions
Guiding question: *will you take a Divvy today?* 

Examples of subquestions to answer:
1. **Rain and ride-hail.** When rain starts, how much do Divvy trips fall, and do Uber/Lyft trips rise in step? How
   many car trips appear for each lost bike trip?
2. **Head- and tailwind.** How much does a headwind lengthen a ride, and does a tailwind give the time back? Does wind
   keep riders home?
3. **Classic vs electric.** Do cold and rain push riders onto e-bikes?

## Proposed additional datasets
| Dataset | What it gives, and why we need it | Access | Size, format |
|---|---|---|---|
| Open-Meteo archive, Loop grid point | Hourly wind, temperature, rain and snow downtown, with no gaps. Wind direction against a trip's bearing gives its headwind (RQ2); weather bins for e-bike choice (RQ3). | free API | 120k hourly rows, JSON |
| NOAA ISD and IEM ASOS gauges, Midway and O'Hare | Rain as measured, not modelled (the model smooths rain over hours and ~25 km). Minute data time each rain onset (RQ1); hourly data check the model. | free downloads | 525k hourly rows; 7.2M minute rows, CSV |
| Chicago ride-hail trips (TNP) | Uber/Lyft trips: shows whether riders lost to rain reappear in cars (RQ1). | Data Portal, Socrata API | counts per 15 min, 2 MB (not the ~112M raw trips/year) |
| Divvy live feed, archived | E-bikes docked at each rack at one moment. Riders can only pick an e-bike that is there, so this separates choice from supply (RQ3). | Wayback Machine | 8 snapshots, JSON |

All are public and downloaded. For ride-hail we download city-wide counts per 15 minutes, not individual trips, for
April–October 2019, April 2022 and April 2024. Sources and commands: `data/README.md`.

## Methods
**P2: pipeline and descriptive statistics (done).** The course's Divvy entry stops in 2024, and the bucket's file listing
stops at 2024-11. We also download the later months by name (`YYYYMM-divvy-tripdata.zip`), giving 95 zips from June 2013
to August 2026. We harmonise two schemas, 8 headers and 3 station-ID schemes into one parquet table (57.4M trips), link
2,485 stations across schemes, and filter every era alike (60 s–24 h, closures, test stations). The notebook covers
formats, missing values, distributions, correlations, the joins, and a first estimate per RQ.

**First estimates (P2).** Shared rules: compare within the same month, hour and route (fixed effects); standard errors
clustered by day; placebos with next week's weather.
- **RQ1, event study.** Rain onset = first wet minute at Midway or O'Hare after ≥ 2 dry hours. Divvy and ride-hail
  counts against dry days at the same clock time, averaged over storms (bootstrap CIs); trips lost vs gained.
- **RQ2, within-route regression.** Headwind = wind speed × cos(trip bearing − wind direction). log(ride time) on
  headwind with station-pair and date-hour fixed effects, per year, pooled by inverse variance; daily trips on wind.
- **RQ3, choice regression.** Share of departures taken on an e-bike, on hourly weather bins, with station × hour and
  month fixed effects. The archived live feed shows how often racks had no e-bike.

**Planned for P3.** Ride-hail for April–October 2021–24; e-bike choice only where both bike types were available
(each rack's stock rebuilt from trips, checked against the archived feed); wind route by route; one daily model of all
weather effects; robustness checks; an interactive forecast built from the fitted models.

## Proposed timeline
| Week | Milestone |
|---|---|
| 9–15 Nov | Add 2021–24 ride-hail data; daily weather model |
| 16–22 Nov | Robustness per question |
| 23–29 Nov | Final figures; forecast prototype |
| 30 Nov–6 Dec | Story text and website (Jekyll, GitHub Pages) |
| 7–13 Dec | Review, accessibility pass, notebook clean-up |
| 14–18 Dec | Final checks, contributions; P3 due 18 Dec |

## Organisation within the team
TODO: names and roles. Internal milestones: data and notebook frozen 22 Nov; figures 29 Nov; story draft 6 Dec.

| Member | Responsibilities |
|---|---|
| TODO | data pipeline, notebook |
| TODO | RQ1 rain and ride-hail |
| TODO | RQ2 wind |
| TODO | RQ3 e-bikes |
| TODO | story and website |

Each owner writes the story chapter of their question.

## Questions for TAs
Is it acceptable to use the ride-hail data as server-side 15-minute aggregates rather than individual trips?

## Repository
`results.ipynb` (initial results); `src/` (data, models, scripts incl. `run_all.sh`); `tests/`; `pip_requirements.txt`.
