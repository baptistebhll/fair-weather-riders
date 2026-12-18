# Fair-weather riders: what Chicago's weather does to a Divvy ride

**Data story:** https://epfl-ada.github.io/ada2026-ada-2026-project-group-61/

**Results notebook:** [`results.ipynb`](results.ipynb): the data, its cleaning, and for each research question the method, results and limits.

## Abstract
We study how the weather changes the way people use Divvy, Chicago's bike-share system, using all 24 million trips from January 2021 to May 2025, hourly and minute-level weather, and city-wide Uber/Lyft counts. When rain starts, do riders give up and take a car instead? Do cold and rain push them onto e-bikes? How much does a headwind slow a ride, and does a tailwind give the time back? To separate weather from season, each analysis compares like with like: the same storm minute by minute, the same route in the same hour, the same station in the same month.

## Research questions
1. When rain starts, how much do Divvy trips fall, and do Uber/Lyft trips rise at the same time?
2. After the rain, who comes back first: electric or classic bikes, members or casual riders, and does it depend on the season?
3. How much does wind reduce riding, how much does a headwind lengthen a ride, and does a tailwind give the time back?
4. How does temperature change who rides, on which bike, when and how far?

### Extensions
Of the five further questions we listed in P2, the data story answers one and part of another:
- Does the same temperature affect bike use differently in spring and autumn? Yes: below comfortable temperatures, occasional riding falls more steeply in spring than in autumn (RQ4).
- Are weekend trips more sensitive to bad weather than weekday trips? Partly: ride-hail rises less with rain at weekends, but with 13 weekend storms the difference is uncertain (RQ1).

Three remain open:
- Does morning rain affect evening bike use after the weather improves?
- Do trips finish faster when rain starts during a ride, and does this differ by bike type?
- Can travel times across routes reveal wind direction, validated against ERA5?

## Data sources
| Dataset | What we use it for | Access | Size, format |
|---|---|---|---|
| ERA5 reanalysis (Open-Meteo archive), Loop grid point | Hourly temperature, rain, snow and wind: the weather of every hour (RQ2–4) and each trip's headwind (RQ3). | free API | hourly, 2021–2025, JSON |
| IEM 1-minute rain gauges, Midway and O'Hare | Rain minute by minute. The reanalysis smooths rain over hours and 25 km, too coarse to time a storm (RQ1). | free download | one CSV per station and month, March–November 2023–24 (120 MB) |
| Chicago ride-hail trips (TNP) | Uber and Lyft trips, to see whether riders lost to rain take cars (RQ1). The portal counts them per 15 minutes for us. | Data Portal, Socrata API | counts per 15 minutes, city-wide and by trip distance, April–October 2023 and 2024 (about 25 MB of CSV) |

## Methods
We analyse 24.3 million Divvy trips from January 2021 to May 2025, when station IDs were stable. We exclude rides shorter than 60 seconds or longer than 24 hours and trips involving test stations. The reproducible dataset build and its data-quality decisions are documented in `data/README.md`.

Weather moves with the season, the time of day and the rest of the weather, so each analysis compares like with like:
- **RQ1, rain and ride-hail.** An event study of 48 storms in the April–October seasons of 2023 and 2024. A storm starts between 6 a.m. and 9 p.m. after at least two dry hours at the Midway or O'Hare one-minute gauges, with at least 0.5 mm in its first hour. Divvy departures and ride-hail pickups are counted per 15 minutes and compared with rain-free days of the same year, month, time of day and day type, with no rain within three hours; each storm is scaled by its own activity 30 to 120 minutes before the rain. 95% intervals come from 2,000 resamples of storm dates.
- **RQ2, after the rain.** Each rainy hour is compared with dry hours of the same month, clock hour, day type and temperature band, at comparable rain rates; winter comparisons use snow-free hours. Hours are split by stage of the shower (first rainy hour, continuing rain, first dry hour), then by bike type, rider type, season and time of day.
- **RQ3, wind.** Each windy hour is compared with calm hours (under 3 m/s) of the same month, clock hour and day type, in the same 5 °C band, with no rain or snow; 95% intervals come from resampling whole months. For the ride-time cost, each trip's headwind is the wind along its direction of travel, wind speed × cos(trip bearing − wind direction), and its duration is compared with other trips on the same station pair; next week's wind serves as a placebo.
- **RQ4, temperature.** Regression models hold year and month, weekday, US federal holidays, day length, rain, snow and wind fixed, and for trips also departure time, rider type and station or route; at each temperature we predict over the same mix of everything else. These are adjusted associations, not causal effects. Intervals are pointwise 95%.

Weather is one ERA5 grid point over the Loop, and we see recorded trips, not how many bikes were docked or why anyone stayed in; the story's closing section lists the limits in full.

We dropped three alternatives:
- Trips since 2013: linking three station-ID systems tripled the data, complicated validation, and barely changed the wind and e-bike estimates.
- Gender and age comparisons: these fields disappear after 2019, requiring a separate study period.
- Open-Meteo's default series: model changes introduce wind discontinuities; ERA5 provides consistency.

## Contributions
Team KungFuPandas:
- **Baptiste Bouilhol**: data pipeline (Divvy trips, ERA5 weather, rain gauges, ride-hail counts, shared panels; `src/data`, `src/scripts`); rain and ride-hail analysis and chapter.
- **Grégoire Fischer**: after-the-rain analysis and chapter: stages of a shower, electric vs classic bikes, members vs casual riders, seasons.
- **Anatole Debierre**: wind analysis and chapter; the README; the website layout and chart style.
- **Eloi des Robert**: temperature analysis and chapter; worked on the P2 rain-onset analysis.
- **Eliott Cuvillier**: Divvy build pipeline; the combined story notebook; the story's opening and closing, and editing.

## Reproduce
Python 3.12: `pip install -r pip_requirements.txt`, then `bash src/scripts/run_all.sh` to download and build the data (see `data/README.md`), then run `results.ipynb`. The notebook calls the code in `src/`: `src/data` builds the datasets and `src/models` has one module per research question. The data story's source is `website/story.ipynb`, which `website/build.py` turns into the website.

<sub>We used AI assistants to organise and rephrase this README, to help with data manipulation techniques, to refactor and reformat the repository, and to draft and build the data story website. We also brainstormed with them extensively, as a sounding board rather than a source of finished ideas: every idea we kept was substantially reshaped by the team through many rounds of our own feedback.</sub>
