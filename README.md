# Fair-weather riders: what Chicago's weather does to a Divvy ride

## Abstract
We study how the weather changes the way people use Divvy, Chicago's bike-share system, using all 24 million trips
from January 2021 to May 2025, hourly and minute-level weather, and city-wide Uber/Lyft counts. When rain starts, do
riders give up and take a car instead? Do cold and rain push them onto e-bikes? How much does a headwind slow a ride,
and does a tailwind give the time back? To separate weather from season, each analysis compares like with like: the
same storm minute by minute, the same route in the same hour, the same station in the same month. The analyses cover the
whole network; the data story will use one real route, Theater on the Lake to Navy Pier, as a running example and end
with an interactive forecast where readers set the weather and see what happens to their ride.

## Research questions
1. When rain starts, how much do Divvy trips fall, and do Uber/Lyft trips rise at the same time?
2. How much does a headwind lengthen a ride, and does a tailwind give the time back?
3. Do cold and rain push riders onto e-bikes?

Together they answer one question: will you take a Divvy today?

## Proposed additional datasets
| Dataset | What we use it for | Access | Size, format |
|---|---|---|---|
| ERA5 reanalysis (Open-Meteo archive), Loop grid point | Hourly temperature, rain, snow and wind: each trip's headwind (RQ2) and weather bins (RQ3). | free API | hourly, 2021–2025, JSON |
| IEM 1-minute rain gauges, Midway and O'Hare | Rain minute by minute. The reanalysis smooths rain over hours and 25 km, too coarse to time a storm (RQ1). | free download | one CSV per station and month, March–November 2023–24 (120 MB) |
| Chicago ride-hail trips (TNP) | Uber and Lyft trips, to see whether riders lost to rain take cars (RQ1). The portal counts them per 15 minutes for us. | Data Portal, Socrata API | counts per 15 minutes, April–June 2024 so far (under 1 MB) |

## Methods
We use January 2021 to May 2025, the only stretch in which Divvy kept one set of station IDs: it changed them in
December 2020 and again in June 2025. That is 24.3 million trips in 53 monthly files, about 2 GB. Divvy's file
listing stops at November 2024, so we fetch the later months by name. The trips go into one table, split by month,
which DuckDB queries without loading it into memory. A station is its ID; about 0.3% of trip ends sit on an ID shared by
two places, and we ignore them. Every year gets the same filters: rides of 60 s to 24 h, no test stations.

Each estimate comes with a 95% confidence interval:
- RQ1 is an event study. A rain onset is the first wet minute at Midway or O'Hare after two dry hours. We compare Divvy
  and ride-hail counts per 15 minutes with rain-free bins at the same clock time, day type and month, and average over
  storms.
- RQ2 regresses log ride time on the headwind, wind speed × cos(trip bearing − wind direction), with fixed effects for
  the station pair and the date-hour. We fit one model per year and pool them; next week's wind is the placebo.
- RQ3 regresses the e-bike share of departures on hourly weather bins, with station × hour × weekend and month fixed
  effects, one model per year.

First results (notebook section 7): one to two hours into a rain, Divvy trips are down 46% (48 storms) and ride-hail is
up 9% (17 storms). A headwind adds 0.46% per m/s to a classic-bike member's ride time, and a tailwind
takes as much off. At −5 to 0 °C, members' e-bike share is 5.4 points higher than at 15–20 °C, and casual riders' 8.9.

We dropped three alternatives:
- All trips since 2013, with stations linked across Divvy's three ID systems by distance and name. We built it, but it
  tripled the data, was hard to check, and barely changed the RQ2 and RQ3 estimates.
  [An open-source attempt](https://github.com/MisterClean/divvy-station-analysis) leaves over 1,000 station pairs to
  check by hand.
- Who stays home in bad weather (women, older members). Divvy stopped publishing gender and birth year after 2019, so
  this would need a second period of trips and weather.
- Open-Meteo's default weather series. Its wind jumps when its model changes, so we use ERA5 throughout.

For P3 we will add more ride-hail storms, limit e-bike choice to racks that had both bike types, look at wind route by
route, fit one daily model of all weather effects, and build the forecast.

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
Python 3.12: `pip install -r pip_requirements.txt`, `bash src/scripts/run_all.sh`, then `results.ipynb` (details in
`data/README.md`).

<sub>We used AI assistants to organise and rephrase this README and to help with data manipulation techniques. We also
brainstormed with them extensively, as a sounding board rather than a source of finished ideas: every idea we kept was
substantially reshaped by the team through many rounds of our own feedback.</sub>
