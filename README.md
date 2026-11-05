# Fair-weather riders: what Chicago's weather does to a Divvy ride

## Abstract
We study how the weather changes the way people use Divvy, Chicago's bike-share system. We use all Divvy trips
from 2013 to 2026, hourly and minute-level weather, and city-wide Uber/Lyft counts. When rain starts, do riders
give up, and do they take a car instead? Do cold and rain push riders onto e-bikes? How much does a headwind slow a
ride, and does a tailwind give the time back? Which riders stay home when the weather turns? To separate weather from
season, each analysis compares like with like: the same storm minute by minute, the same route in the same hour, the
same station in the same month. The data story will follow one real route, Theater on the Lake to Navy Pier, and end
with an interactive forecast where readers set the weather and see what happens to their ride.

## Research questions
Guiding question: *will you take a Divvy today?*
1. **Rain and ride-hail.** When rain starts, how much do Divvy trips fall, and do Uber/Lyft trips rise at the same
   time? How many car trips appear for each bike trip lost?
2. **Headwind and tailwind.** How much does a headwind lengthen a ride, and does a tailwind give the time back?
3. **Classic or electric.** Do cold and rain push riders onto e-bikes?
4. **Who stays home (sidebar).** Does bad weather cut some riders' trips more than others: casual riders versus
   members, women versus men, older versus younger members? Gender and age are only published for members up to 2019.

## Proposed additional datasets
| Dataset | What we use it for | Access | Size, format |
|---|---|---|---|
| Open-Meteo archive, Loop grid point | Hourly temperature, rain, snow and wind. Wind direction and a trip's bearing give its headwind (RQ2); weather bins for RQ3 and RQ4. | free API | hourly, 2013–2026, JSON |
| IEM 1-minute rain gauges, Midway and O'Hare | Measured rain, minute by minute. The reanalysis smooths rain over hours and about 25 km, too coarse to time a storm (RQ1). | free download | one CSV per station and month (300 MB) |
| Chicago ride-hail trips (TNP) | Uber and Lyft trips, to see whether riders lost to rain take cars (RQ1). The portal counts them per 15 minutes for us. | Data Portal, Socrata API | counts per 15 minutes, 2 MB |

## Organisation within the team
TODO: names and roles. Internal milestones: data and notebook frozen 22 Nov; figures 29 Nov; story draft 6 Dec.

| Member | Responsibilities |
|---|---|
| TODO | data pipeline, notebook |
| TODO | RQ1 rain and ride-hail |
| TODO | RQ2 wind |
| TODO | RQ3 e-bikes |
| TODO | RQ4 sidebar, story and website |

Each owner writes the story chapter of their question.

## Reproduce
Python 3.12: `pip install -r pip_requirements.txt`, then `bash src/scripts/run_all.sh` (about 1.5 h; add `analyses` to
rerun only the four questions, about 7 min), then run `results.ipynb`. Details are in `data/README.md`.
