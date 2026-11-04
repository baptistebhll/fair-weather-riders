"""RQ4, who stays home: does bad weather cut some riders' trips more than others? The design is in results.ipynb, 7.4.

Divvy publishes three rider fields: member or casual (every year), and gender and birth year (members, July 2013 to
2019). For each split, the daily share of one group (women; members aged 45 and over; casual riders) on bins of the
day's weather, with year x month and day-type fixed effects, weighted by trips, SE clustered by week. Placebo: the
weather one week later.

Run from the repository root:  python -m src.models.rq4_demographics   (~10 s, output in data/processed/rq4_demographics/)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import divvy, eda
from src.models.fixed_effects import demean, ols_cluster
from src.utils import paths

TBINS = [-15, -10, -5, 0, 5, 10, 15, 25]     # 5 C bins of the daytime mean temperature, ref 20-25 C
WEATHER = ["temp", "wet_hours", "snow"]
GROUPS = {"women (members)": ("women", "gendered"),        # group: (its trips, trips of the population it is part of)
          "aged 45+ (members)": ("older", "aged"),
          "casual riders": ("casual", "riders")}
COUNTS = """SELECT started_at::DATE date,
    count(*) FILTER (WHERE rider = 'member' AND gender = 'Female') women,
    count(*) FILTER (WHERE rider = 'member' AND gender IN ('Female', 'Male')) gendered,
    count(*) FILTER (WHERE rider = 'member' AND year - birth_year BETWEEN 45 AND 80) older,
    count(*) FILTER (WHERE rider = 'member' AND year - birth_year BETWEEN 16 AND 80) aged,
    count(*) FILTER (WHERE rider = 'casual') casual, count(*) FILTER (WHERE rider IN ('member', 'casual')) riders
FROM trips GROUP BY 1"""


def panel() -> pd.DataFrame:
    """One row per day: trips of each group and population, the day's weather and next week's."""
    g = divvy.con().sql(COUNTS).df()
    g["date"] = pd.to_datetime(g.date)
    d = eda.daily_panel("era5")[["date", "year", "month", "weekend"] + WEATHER].merge(g, on="date")
    nxt = d[["date"] + WEATHER].assign(date=d.date - pd.Timedelta(days=7))
    return d.merge(nxt, on="date", suffixes=("", "_p"))


def feats(d: pd.DataFrame, sfx: str = "") -> pd.DataFrame:
    """Weather indicators of the day (or of next week with sfx='_p'): temperature bins, wet hours, snow."""
    t = np.clip(np.floor(d["temp" + sfx] / 5) * 5, -15, 25)
    wet = d["wet_hours" + sfx]
    F = {f"t{b:+d}": t == b for b in TBINS}
    F |= {"wet_1-2": wet.between(1, 2), "wet_3-5": wet.between(3, 5), "wet_6+": wet >= 6, "snow": d["snow" + sfx] > 0}
    return pd.DataFrame(F).astype(float)


def fit(d: pd.DataFrame) -> pd.DataFrame:
    """Per group: change in its share (pp) vs a dry 20-25 C day in the same month and day type, for the actual and the
    placebo weather. Days with fewer than 50 trips in the population (closures) are left out."""
    rows = []
    for group, (num, den) in GROUPS.items():
        s = d[d[den] >= 50].reset_index(drop=True)
        share, w = 100 * s[num] / s[den], s[den].to_numpy(float)
        fe = [pd.factorize(s.year * 100 + s.month)[0], s.weekend.astype(int).to_numpy()]
        cl = pd.factorize(s.date.dt.strftime("%G-%V"))[0]
        for sfx, tag in [("", "actual"), ("_p", "placebo (next week)")]:
            X = feats(s, sfx)
            X = X.loc[:, X.sum() > 0]
            M = demean(np.column_stack([share, X]), fe, w)
            b, V = ols_cluster(M[:, 0], M[:, 1:], cl, w)
            se = np.sqrt(np.diag(V))
            rows += [dict(group=group, weather=tag, term=t, pp=b[i], lo=b[i] - 1.96 * se[i], hi=b[i] + 1.96 * se[i],
                          days=len(s), mean_share=100 * s[num].sum() / s[den].sum()) for i, t in enumerate(X.columns)]
    return pd.DataFrame(rows)


def main():
    """Fit every split and write share_by_weather.csv."""
    R = fit(panel())
    R.to_csv(paths.out(4) / "share_by_weather.csv", index=False)
    print(R.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
