"""
Generate all seven Jupyter notebooks for the European Football Divide project.
Usage:
   python build_notebooks.py          # generate notebooks
   python build_notebooks.py --test   # run smoke tests first
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import nbformat as nbf


NOTEBOOKS_DIR = Path("notebooks")
NOTEBOOKS_DIR.mkdir(exist_ok=True)


def md(text: str):
   return nbf.v4.new_markdown_cell(text.strip("\n"))


def code(text: str):
   return nbf.v4.new_code_cell(text.strip("\n"))


def write_notebook(path: Path, cells: list):
   nb = nbf.v4.new_notebook()
   nb.cells = cells
   nb.metadata = {
       "kernelspec": {
           "display_name": "Python 3",
           "language": "python",
           "name": "python3",
       },
       "language_info": {"name": "python", "version": "3.11"},
   }
   with open(path, "w", encoding="utf-8") as f:
       nbf.write(nb, f)
   print(f"  wrote {path}")


IMPORTS = """
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))

from _utils import (
   LEAGUES, scrape_league, enrich_dataframe,
   build_league_chart, build_comparison_chart, build_frequency_tables,
   THREE_POINT_START,
)
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.io as pio

# Save an HTML copy of each chart too, so Quarto can show it on the website
pio.renderers.default = "plotly_mimetype+notebook_connected"
"""


def _resolve_outlier_code():
   return """
# Resolve missing y-values from actual data
for o in outliers:
   if o.get("y") is None:
       match = df[df["Season"] == o["season"]]
       if not match.empty:
           o["y"] = int(match["Title-Winning Points"].iloc[0])
"""


def build_premier_league():
   cells = [
       md("""
# Premier League: The Growing Divide
**33 seasons of English football's increasing stratification**

*Eric Schnitger, 2026*

---

## Key Findings

- The gap averaged **44 points** in the first ten 38-game seasons (1995/96 to 2004/05)
  and **54** in the last ten
- Since 1995/96, title-winning points have risen about **0.36 a season** and
  fourth-from-bottom points have slipped about **0.13**
- The gap was widest from **2015/16 to 2019/20**, averaging 57. It has averaged 52 since
- **Five clubs** (Manchester United, Arsenal, Liverpool, Chelsea and Manchester City)
  fill **80%** of top-four places

*The gap is the champion's points minus those of the club fourth from bottom, the
lowest safe place in most seasons. The first three seasons had 22 clubs and 42 games, so their
points totals run higher.*

       """),
       code(IMPORTS),
       code("""
config = LEAGUES["premier_league"]
df = scrape_league("premier_league", cache_dir="../data")
df = enrich_dataframe(df)

print(f"Loaded {len(df)} seasons")
df[["Season", "Champion", "Title-Winning Points",
   "Survived Relegation", "Relegation Survival Points",
   "Relegated 1", "Relegated 2", "Relegated 3"]].tail(10)
"""),
       md("## Interactive Analysis\n\nUse the **dropdown** to switch eras."),
       code("""
eras = [
   {"label": "Full History (1992-2025)",
    "start": df["Season"].iloc[0], "end": df["Season"].iloc[-1],
    "title": "Premier League: The Growing Divide (1992-2025)"},
   {"label": "38-Game Seasons (1995-2025)",
    "start": "1995/96", "end": df["Season"].iloc[-1],
    "title": "Premier League: 38-Game Seasons (1995-2025)"},
   {"label": "Pre-Abramovich (1992-2003)",
    "start": "1992/93", "end": "2002/03",
    "title": "Premier League: Pre-Abramovich Era"},
   {"label": "Oligarch Era (2003-2016)",
    "start": "2003/04", "end": "2015/16",
    "title": "Premier League: The Oligarch Era"},
   {"label": "Pep/Klopp Era (2016-2025)",
    "start": "2016/17", "end": df["Season"].iloc[-1],
    "title": "Premier League: The Pep/Klopp Era"},
]

outliers = [
   {"season": "2003/04", "y": 90,  "text": "Invincibles", "color": "#FFD54F", "ax": -50, "ay": -30},
   {"season": "2015/16", "y": 81,  "text": "Leicester!",  "color": "#66FF66", "ax": -50, "ay": -30},
   {"season": "2017/18", "y": 100, "text": "100 pts",     "color": "#4FC3F7", "ax": 0,   "ay": -25},
   {"season": "2019/20", "y": 99,  "text": "COVID",       "color": "#EF5350", "ax": 40,  "ay": -20},
]
""" + _resolve_outlier_code()),
       code("fig = build_league_chart(df, config, eras=eras, outliers=outliers)\nfig"),
       md("## Top 4 Concentration"),
       code("""
top4, relegated = build_frequency_tables(df, config)
top4.head(10).style.format({"Percentage": "{:.1f}%"}).hide(axis="index")
"""),
       md("## Bottom-Three Finishes"),
       code("""
relegated.head(10).rename(columns={"Times Relegated": "Bottom-Three Finishes"}).style.hide(axis="index")
"""),
       md("## Era Comparison"),
       code("""
rows = []
for era in eras:
   if era["start"] not in df["Season"].values:
       continue
   s = df[df["Season"] == era["start"]].index[0]
   e = df[df["Season"] == era["end"]].index[0]
   sub = df.iloc[s:e+1]
   rows.append({
       "Era": era["label"].split("(")[0].strip(),
       "Seasons": len(sub),
       "Avg Title": round(sub["Title-Winning Points"].mean(), 1),
       "Avg 4th from Bottom": round(sub["Relegation Survival Points"].mean(), 1),
       "Avg Gap": round(sub["Gap"].mean(), 1),
       "Avg Ratio": round(sub["Ratio"].mean(), 2),
   })
pd.DataFrame(rows).style.format({"Avg Ratio": "{:.2f}x"}).hide(axis="index")
"""),
   ]
   write_notebook(NOTEBOOKS_DIR / "01_premier_league.ipynb", cells)


def build_bundesliga():
   cells = [
       md("""
# Bundesliga: Bayern's Iron Grip
**33 seasons of German football's competitive imbalance**

*Eric Schnitger, 2026*

---

## Key Findings

- Bayern have finished top in **22 of 33** seasons (67%), including 12 of the last 14
- The average gap grew from **38 points** (1995/96 to 2004/05) to **52** over the last ten
  seasons, a faster rise than in England
- **Dortmund** are the only other club to win back-to-back titles (1995 and 1996, 2011 and 2012)
- **Leverkusen** ended a run of 11 straight Bayern titles in 2023/24

*The gap is the champion's points minus those of the club fourth from bottom, the
lowest safe place in most seasons. Seasons before 1995/96 are left out of the averages
because Germany gave two points for a win until the mid-1990s, which makes the early gaps look
smaller. Averages are scaled to 38 games.*

       """),
       code(IMPORTS),
       code("""
config = LEAGUES["bundesliga"]
df = scrape_league("bundesliga", cache_dir="../data")
df = enrich_dataframe(df)
print(f"Loaded {len(df)} seasons")
df[["Season", "Champion", "Title-Winning Points",
   "Survived Relegation", "Relegation Survival Points"]].tail(10)
"""),
       md("## Interactive Analysis"),
       code("""
eras = [
   {"label": "Full History (1992-2025)",
    "start": df["Season"].iloc[0], "end": df["Season"].iloc[-1],
    "title": "Bundesliga: Title vs. Relegation (1992-2025)"},
   {"label": "Three-Point Era (1995-2025)",
    "start": "1995/96", "end": df["Season"].iloc[-1],
    "title": "Bundesliga: Three-Point Era (1995-2025)"},
   {"label": "Pre-Guardiola (1992-2013)",
    "start": "1992/93", "end": "2012/13",
    "title": "Bundesliga: Traditional Era"},
   {"label": "Modern Bayern (2013-2025)",
    "start": "2013/14", "end": df["Season"].iloc[-1],
    "title": "Bundesliga: Modern Bayern"},
]

outliers = [
   {"season": "2012/13", "y": None, "text": "Bayern Treble", "color": "#EF5350", "ax": 0, "ay": -25},
]
""" + _resolve_outlier_code()),
       code("fig = build_league_chart(df, config, eras=eras, outliers=outliers)\nfig"),
       md("## Top 4 Concentration"),
       code("""
top4, relegated = build_frequency_tables(df, config)
top4.head(10).style.format({"Percentage": "{:.1f}%"}).hide(axis="index")
"""),
       md("## Bottom-Three Finishes"),
       code("""
relegated.head(10).rename(columns={"Times Relegated": "Bottom-Three Finishes"}).style.hide(axis="index")
"""),
   ]
   write_notebook(NOTEBOOKS_DIR / "02_bundesliga.ipynb", cells)


def build_la_liga():
   cells = [
       md("""
# La Liga: The Duopoly and Beyond
**33 seasons of Real-Barca dominance in Spain**

*Eric Schnitger, 2026*

---

## Key Findings

- Barcelona and Real Madrid have won **27 of 33** titles
- Three other clubs share the remaining six: **Atletico Madrid** (1996, 2014, 2021),
  **Valencia** (2002, 2004) and **Deportivo La Coruña** (2000)
- Title points peaked at **100** (2011/12 and 2012/13)
- The average gap grew from **36 points** (1995/96 to 2004/05) to **50** over the last ten
  seasons. It peaked at 56 from 2010/11 to 2014/15 and has been near 50 since

*The gap is the champion's points minus those of the club fourth from bottom, the
lowest safe place in most seasons. Seasons before 1995/96 are left out of the averages
because Spain gave two points for a win until the mid-1990s, which makes the early gaps look
smaller. Averages are scaled to 38 games.*

       """),
       code(IMPORTS),
       code("""
config = LEAGUES["la_liga"]
df = scrape_league("la_liga", cache_dir="../data")
df = enrich_dataframe(df)
print(f"Loaded {len(df)} seasons")
df.tail(10)
"""),
       md("## Interactive Analysis"),
       code("""
eras = [
   {"label": "Full History (1992-2025)",
    "start": df["Season"].iloc[0], "end": df["Season"].iloc[-1],
    "title": "La Liga: The Duopoly (1992-2025)"},
   {"label": "Three-Point Era (1995-2025)",
    "start": "1995/96", "end": df["Season"].iloc[-1],
    "title": "La Liga: Three-Point Era (1995-2025)"},
   {"label": "Classic Era (1992-2004)",
    "start": "1992/93", "end": "2003/04",
    "title": "La Liga: Classic Duopoly"},
   {"label": "Messi/Ronaldo (2004-2018)",
    "start": "2004/05", "end": "2017/18",
    "title": "La Liga: The Messi/Ronaldo Era"},
   {"label": "Post-Legends (2018-2025)",
    "start": "2018/19", "end": df["Season"].iloc[-1],
    "title": "La Liga: Post-Legends"},
]

outliers = [
   {"season": "2011/12", "y": None, "text": "Real 100 pts",   "color": "#FFD54F", "ax": 40,  "ay": -25},
   {"season": "2013/14", "y": None, "text": "Atletico title", "color": "#26C6DA", "ax": -50, "ay": -30},
]
""" + _resolve_outlier_code()),
       code("fig = build_league_chart(df, config, eras=eras, outliers=outliers)\nfig"),
       md("## Top 4 Concentration"),
       code("""
top4, relegated = build_frequency_tables(df, config)
top4.head(10).style.format({"Percentage": "{:.1f}%"}).hide(axis="index")
"""),
       md("## Bottom-Three Finishes"),
       code("""
relegated.head(10).rename(columns={"Times Relegated": "Bottom-Three Finishes"}).style.hide(axis="index")
"""),
   ]
   write_notebook(NOTEBOOKS_DIR / "03_la_liga.ipynb", cells)


def build_ligue_1():
   cells = [
       md("""
# Ligue 1: The PSG Effect
**French football before and after the Qatari takeover**

*Eric Schnitger, 2026*

---

## Key Findings

- Before the 2011 takeover, **nine clubs** finished top in 19 seasons
- Since then, PSG have finished top in **11 of 14**
- **Montpellier (2012)**, **Monaco (2017)** and **Lille (2021)** are the exceptions
- The average gap grew from **34 points** (1995/96 to 2004/05) to **51** over the last ten
  seasons

*The gap is the champion's points minus those of the club fourth from bottom, the
lowest safe place in most seasons. Seasons before 1995/96 are left out of the averages
because France gave two points for a win until the mid-1990s, which makes the early gaps look
smaller. Averages are scaled to 38 games. The 2019/20 season was
abandoned after 28 rounds, so its totals are low. Marseille finished top in 1992/93 but
were later stripped of the title.*

       """),
       code(IMPORTS),
       code("""
config = LEAGUES["ligue_1"]
df = scrape_league("ligue_1", cache_dir="../data")
df = enrich_dataframe(df)
print(f"Loaded {len(df)} seasons")
df.tail(10)
"""),
       md("## Interactive Analysis"),
       code("""
eras = [
   {"label": "Full History (1992-2025)",
    "start": df["Season"].iloc[0], "end": df["Season"].iloc[-1],
    "title": "Ligue 1: The PSG Effect (1992-2025)"},
   {"label": "Three-Point Era (1995-2025)",
    "start": "1995/96", "end": df["Season"].iloc[-1],
    "title": "Ligue 1: Three-Point Era (1995-2025)"},
   {"label": "Open Era (1992-2001)",
    "start": "1992/93", "end": "2000/01",
    "title": "Ligue 1: The Open Era"},
   {"label": "Lyon Dynasty (2001-2008)",
    "start": "2001/02", "end": "2007/08",
    "title": "Ligue 1: Lyon's Seven Titles"},
   {"label": "PSG Era (2011-2025)",
    "start": "2011/12", "end": df["Season"].iloc[-1],
    "title": "Ligue 1: The PSG Era"},
]

notable = [
   ("2011/12", "Montpellier!",  "#66FF66", -50, -30),
   ("2015/16", "PSG dominant",  "#4FC3F7",   0, -25),
   ("2020/21", "Lille upset",   "#FFD54F", -50, -30),
]
outliers = []
for season, text, color, ax, ay in notable:
   match = df[df["Season"] == season]
   if not match.empty:
       outliers.append({
           "season": season,
           "y": int(match["Title-Winning Points"].iloc[0]),
           "text": text, "color": color, "ax": ax, "ay": ay,
       })
"""),
       code("fig = build_league_chart(df, config, eras=eras, outliers=outliers)\nfig"),
       md("## Top 4 Concentration"),
       code("""
top4, relegated = build_frequency_tables(df, config)
top4.head(10).style.format({"Percentage": "{:.1f}%"}).hide(axis="index")
"""),
       md("## Bottom-Three Finishes"),
       code("""
relegated.head(10).rename(columns={"Times Relegated": "Bottom-Three Finishes"}).style.hide(axis="index")
"""),
   ]
   write_notebook(NOTEBOOKS_DIR / "04_ligue_1.ipynb", cells)


def build_serie_a():
   cells = [
       md("""
# Serie A: From Seven Sisters to Juve's Nine
**Four champions in 14 seasons, then one club for nine years, then three in five**

*Eric Schnitger, 2026*

---

## Key Findings

- **Seven Sisters era (1992-2006)**: for all the contenders, only four clubs finished top
  (Milan, Juventus, Lazio and Roma)
- **Calciopoli (2006)** cost Juventus the 2005 and 2006 titles. Inter finished top in each
  of the next four seasons
- **Juventus 2012-2020**: nine consecutive titles
- **Since then**: Inter (2021, 2024), Napoli (2023, 2025) and Milan (2022)
- The average gap grew from **41 points** (1995/96 to 2004/05) to **54** over the last ten
  seasons

*The gap is the champion's points minus those of the club fourth from bottom, the
lowest safe place in most seasons. Seasons before 1995/96 are left out of the averages
because Italy gave two points for a win until the mid-1990s, which makes the early gaps look
smaller. Averages are scaled to 38 games. Titles are counted from the
final table, so Juventus still appear as champions for 2004/05 and 2005/06. Serie A
relegated four clubs a season for much of the 1990s and early 2000s, so the
fourth-from-bottom club in those years often went down.*

       """),
       code(IMPORTS),
       code("""
config = LEAGUES["serie_a"]
df = scrape_league("serie_a", cache_dir="../data")
df = enrich_dataframe(df)
print(f"Loaded {len(df)} seasons")
df.tail(10)
"""),
       md("## Interactive Analysis"),
       code("""
eras = [
   {"label": "Full History (1992-2025)",
    "start": df["Season"].iloc[0], "end": df["Season"].iloc[-1],
    "title": "Serie A: Seven Sisters to Monopoly (1992-2025)"},
   {"label": "Three-Point Era (1995-2025)",
    "start": "1995/96", "end": df["Season"].iloc[-1],
    "title": "Serie A: Three-Point Era (1995-2025)"},
   {"label": "Seven Sisters (1992-2006)",
    "start": "1992/93", "end": "2005/06",
    "title": "Serie A: The Seven Sisters"},
   {"label": "Juve Dynasty (2011-2020)",
    "start": "2011/12", "end": "2019/20",
    "title": "Serie A: Juventus's Nine"},
   {"label": "Post-Juve (2020-2025)",
    "start": "2020/21", "end": df["Season"].iloc[-1],
    "title": "Serie A: Post-Juve"},
]

notable = [
   ("2013/14", "Juve 102 pts",    "#FFD54F",   0, -25),
   ("2022/23", "Napoli dominant", "#26C6DA", -50, -30),
]
outliers = []
for season, text, color, ax, ay in notable:
   match = df[df["Season"] == season]
   if not match.empty:
       outliers.append({
           "season": season,
           "y": int(match["Title-Winning Points"].iloc[0]),
           "text": text, "color": color, "ax": ax, "ay": ay,
       })
"""),
       code("fig = build_league_chart(df, config, eras=eras, outliers=outliers)\nfig"),
       md("## Top 4 Concentration"),
       code("""
top4, relegated = build_frequency_tables(df, config)
top4.head(10).style.format({"Percentage": "{:.1f}%"}).hide(axis="index")
"""),
       md("## Bottom-Three Finishes"),
       code("""
relegated.head(10).rename(columns={"Times Relegated": "Bottom-Three Finishes"}).style.hide(axis="index")
"""),
   ]
   write_notebook(NOTEBOOKS_DIR / "05_serie_a.ipynb", cells)


def build_comparison():
   cells = [
       md("""
# The European Football Divide
**Cross-league comparison of competitive inequality (1992-2025)**

*Eric Schnitger, 2026*

---

## Key Findings

Averages and trends start in **1995/96**, the first season with three points for a win in
all five leagues. They are scaled to a 38-game season.

- **The gap is wider in all five leagues** than it was in the late 1990s
- **The Premier League** has the highest average gap (50 points) but the slowest growth
- **The Bundesliga, Ligue 1 and La Liga** have grown fastest, at about 0.7 points a season
- **Growth has slowed.** Only Serie A had its widest five-year average in the last five
  seasons. Spain and Germany peaked from 2010/11 to 2014/15, England and France from
  2015/16 to 2019/20
- **La Liga** is the most concentrated: three clubs fill 60% of its top-four places

*The gap is the champion's points minus those of the club fourth from bottom, the
lowest safe place in most seasons.*

       """),
       code(IMPORTS),
       code("""
league_data = {}
for key in ["premier_league", "bundesliga", "la_liga", "ligue_1", "serie_a"]:
   config = LEAGUES[key]
   raw = scrape_league(key, cache_dir="../data")
   league_data[key] = enrich_dataframe(raw)
   print(f"  {config.name}: {len(league_data[key])} seasons")

total = sum(len(v) for v in league_data.values())
print(f"\\nTotal: {total} season-records across 5 leagues")

# Three points for a win in every league: used for averages and trends
modern = {k: v[v["Start Year"] >= THREE_POINT_START].reset_index(drop=True)
         for k, v in league_data.items()}
"""),
       md("## The Gap Over Time (Normalized to 38 games)\n\nTrend lines start in 1995/96. Before then, every league here except England gave two points for a win for at least one season, so the earliest gaps are not comparable."),
       code("""
fig = build_comparison_chart(
   league_data,
   metric="Gap (38-game)",
   title="The Growing Divide: Gap Between Champions and Survival (Normalized)",
)
fig
"""),
       md("## Title-Winning Points (Normalized)"),
       code("""
fig = build_comparison_chart(
   league_data,
   metric="Title Pts (38-game)",
   title="Title-Winning Points Across Europe (38-Game Equivalent)",
)
fig
"""),
       md("## Relegation Survival Points (Normalized)"),
       code("""
fig = build_comparison_chart(
   league_data,
   metric="Survival Pts (38-game)",
   title="Relegation Survival Points Across Europe (38-Game Equivalent)",
)
fig
"""),
       md("## Points Ratio (Unit-Free)"),
       code("""
fig = build_comparison_chart(
   league_data, metric="Ratio",
   title="Competitive Inequality: Champion-to-Survival Points Ratio",
)
fig.update_layout(yaxis=dict(title="Ratio (champion pts / survival pts)"))
fig
"""),
       md("## League Summary Statistics (Since 1995/96)"),
       code("""
rows = []
for key, df in modern.items():
   config = LEAGUES[key]
   row = {
       "League": config.name, "Country": config.country,
       "Seasons": len(df), "Teams": config.num_teams,
       "Avg Title (38g)":    round(df["Title Pts (38-game)"].mean(), 1),
       "Avg 4th from Bottom (38g)": round(df["Survival Pts (38-game)"].mean(), 1),
       "Avg Gap (38g)":      round(df["Gap (38-game)"].mean(), 1),
       "Avg Ratio": round(df["Ratio"].mean(), 2),
       "Max Ratio": round(df["Ratio"].max(), 2),
   }
   x = np.arange(len(df)).astype(float)
   y = df["Gap (38-game)"].values.astype(float)
   mask = ~np.isnan(y)
   if mask.sum() >= 3:
       row["Gap Trend (pts/yr)"] = round(np.polyfit(x[mask], y[mask], 1)[0], 3)
   rows.append(row)

pd.DataFrame(rows).style.format({
   "Avg Ratio": "{:.2f}x", "Max Ratio": "{:.2f}x",
   "Gap Trend (pts/yr)": "{:+.3f}",
}).hide(axis="index")
"""),
       md("## Top-3 Club Concentration"),
       code("""
conc = []
for key, df in league_data.items():
   config = LEAGUES[key]
   top4, _ = build_frequency_tables(df, config)
   total_slots = len(df) * 4
   share = top4.head(3)["Top 4 Finishes"].sum() / total_slots * 100
   conc.append({"League": config.name,
                "Top 3 Share (%)": round(share, 1),
                "Color": config.color})

conc_df = pd.DataFrame(conc).sort_values("Top 3 Share (%)")

fig = go.Figure(data=[go.Bar(
   x=conc_df["Top 3 Share (%)"], y=conc_df["League"], orientation="h",
   marker=dict(color=conc_df["Color"].tolist()),
   hovertemplate="<b>%{y}</b><br>%{x:.1f}% of all top-4 slots<extra></extra>",
)])
fig.update_layout(
   template="plotly_dark",
   title="Competitive Concentration: Top 3 Clubs' Share of Top-4 Finishes",
   xaxis=dict(title="% of Top-4 Slots", range=[0, 100]),
   height=400,
)
fig
"""),
       md("## Gap by Decade (Since 1995/96)"),
       code("""
rows = []
for key, df in modern.items():
   config = LEAGUES[key]
   tmp = df.copy()
   tmp["Decade"] = (tmp["Start Year"] // 10) * 10
   tmp["Decade Label"] = tmp["Decade"].astype(str) + "s"
   tmp["Decade Label"] = tmp["Decade Label"].replace({"1990s": "1995-99"})
   for decade, group in tmp.groupby("Decade Label"):
       rows.append({
           "League": config.name, "Decade": decade,
           "Avg Gap (38g)": round(group["Gap (38-game)"].mean(), 1),
       })
decade_df = pd.DataFrame(rows)

fig = go.Figure()
for key in league_data:
   config = LEAGUES[key]
   sub = decade_df[decade_df["League"] == config.name].sort_values("Decade")
   fig.add_trace(go.Bar(
       x=sub["Decade"], y=sub["Avg Gap (38g)"],
       name=config.name, marker=dict(color=config.color, opacity=0.85),
   ))
fig.update_layout(
   template="plotly_dark",
   title="Average Gap by Decade (38-Game Normalized)",
   barmode="group",
   xaxis=dict(title="Decade"),
   yaxis=dict(title="Avg Gap (38g equivalent)"),
   height=500,
   legend=dict(orientation="h", yanchor="top", y=-0.2,
               xanchor="center", x=0.5),
)
fig
"""),
       md("""
## Conclusions

1. **The gap widened everywhere.** All five leagues averaged a bigger gap over the last ten
   seasons than from 1995/96 to 2004/05, by between 10 and 17 points.
2. **Both ends moved, but the top moved more.** Champions collect about 10 points more than
   they did, and the fourth-from-bottom club about 4 fewer.
3. **The timing differs by league.** Spain and Germany peaked in the early 2010s, England
   and France in the late 2010s. Italy's gap is still at its widest.
4. **The low end looks alike.** The fourth-from-bottom club averages 38 to 40 points
   (38-game equivalent) in every league.
5. **The cause is not tested here.** Television and Champions League money is a common
   explanation, but these notebooks hold no revenue data and do not measure the effect of
   rules such as 50+1 or Financial Fair Play.

## Individual Notebooks

- [01_premier_league.ipynb](01_premier_league.ipynb)
- [02_bundesliga.ipynb](02_bundesliga.ipynb)
- [03_la_liga.ipynb](03_la_liga.ipynb)
- [04_ligue_1.ipynb](04_ligue_1.ipynb)
- [05_serie_a.ipynb](05_serie_a.ipynb)
- [07_champions_league.ipynb](07_champions_league.ipynb) (the feedback loop)
       """),
   ]
   write_notebook(NOTEBOOKS_DIR / "06_comparison.ipynb", cells)


def build_champions_league():
   cells = [
       md("""
# Champions League: Europe's Feedback Loop
**How continental competition concentrates success (1992-2025)**

*Eric Schnitger, 2026*

---

## The Question

The Champions League distributes hundreds of millions in prize money each year.
Does that money flow back to the same clubs that already dominate their domestic
leagues, creating a **self-reinforcing cycle**?

## Key Findings

- **Real Madrid** have won **9 of 33** titles since 1992/93
- The **Big 5 leagues** fill 92% of last-four places overall, and all but one since 2005/06
- **Spain and England** account for just over half of all finalists
- The average number of **countries in the last four** fell from 3.75 in the 1990s to about 3 since
- **34 clubs** have reached the last four, but **12 of them** fill roughly three-quarters of the places

*Data note: 1992/93 had a second group stage instead of semi-finals; the
"semi-finalist" slots for that season hold the two group runners-up.*
       """),
       code(IMPORTS + """
from _utils import (
   load_cl_data, enrich_cl_dataframe,
   build_cl_country_dominance_chart, build_cl_winners_chart,
   build_cl_concentration_chart,
)
"""),
       code("""
cl_df = load_cl_data(cache_dir="../data")
cl_df = enrich_cl_dataframe(cl_df)
print(f"Loaded {len(cl_df)} Champions League seasons")
cl_df[["Season", "Winner", "Runner-Up", "Semi-Finalist 1", "Semi-Finalist 2"]].tail(10)
"""),
       md("## Champions League Winners"),
       code("""
fig = build_cl_winners_chart(cl_df)
fig
"""),
       md("""
## Country Dominance Over Time

The stacked area chart shows how many of the four last-four places each
country occupies per season. Outside the Big 5, only a handful of clubs
(Ajax, Porto, PSV, Dynamo Kyiv, Panathinaikos) have broken in.
"""),
       code("""
fig = build_cl_country_dominance_chart(cl_df)
fig
"""),
       md("""
## Concentration Trends

Is the Champions League becoming **less competitive**? We measure this with
rolling 5-season windows: how many **unique winners** and how many **unique
countries** appear in the last four?
"""),
       code("""
fig = build_cl_concentration_chart(cl_df)
fig
"""),
       md("## Top-4 Places by Club"),
       code("""
club_cols = ["Winner", "Runner-Up", "Semi-Finalist 1", "Semi-Finalist 2"]
club_counts = pd.concat([cl_df[c] for c in club_cols]).value_counts()
total_slots = club_counts.sum()
top12_share = club_counts.head(12).sum() / total_slots
print(f"{len(club_counts)} clubs have reached the last four; "
     f"the top 12 fill {top12_share:.0%} of {total_slots} places.")
club_counts.head(12).rename("Top-4 Appearances").to_frame()
"""),
       md("## Country Breakdown: Finals"),
       code("""
from collections import Counter

finalist_countries = list(cl_df["Winner Country"]) + list(cl_df["Runner-Up Country"])
country_counts = Counter(finalist_countries)
country_df = pd.DataFrame(
   sorted(country_counts.items(), key=lambda x: -x[1]),
   columns=["Country", "Finals Appearances"]
)
country_df["Win %"] = country_df["Country"].apply(
   lambda c: round((cl_df["Winner Country"] == c).sum() / country_counts[c] * 100, 1)
)
country_df.style.hide(axis="index")
"""),
       md("## Same-Country Finals"),
       code("""
same_country = cl_df[cl_df["Same Country Final"]]
print(f"{len(same_country)} finals between clubs from the same country:\\n")
same_country[["Season", "Winner", "Runner-Up", "Winner Country"]].style.hide(axis="index")
"""),
       md("## Diversity of the Last Four"),
       code("""
fig = go.Figure()
fig.add_trace(go.Scatter(
   x=cl_df["Season"],
   y=cl_df["Unique Countries in Top 4"],
   mode="lines+markers",
   name="Unique Countries",
   line=dict(color="#26C6DA", width=3),
   marker=dict(size=6),
   hovertemplate="<b>%{x}</b><br>%{y} countries<extra></extra>",
))

x_num = np.arange(len(cl_df)).astype(float)
y_vals = cl_df["Unique Countries in Top 4"].values.astype(float)
coeffs = np.polyfit(x_num, y_vals, 1)
fig.add_trace(go.Scatter(
   x=cl_df["Season"],
   y=np.polyval(coeffs, x_num),
   name=f"Trend ({coeffs[0]:+.3f}/season)",
   mode="lines",
   line=dict(color="#26C6DA", width=2, dash="dash"),
   hoverinfo="skip",
))

fig.update_layout(
   template="plotly_dark",
   title="How Many Countries Reach the CL Last Four?",
   height=400,
   xaxis=dict(tickangle=-45, dtick=3),
   yaxis=dict(title="Unique Countries", range=[0, 5]),
   hovermode="x unified",
)
fig
"""),
       md("## Decade-by-Decade Winners"),
       code("""
tmp = cl_df.copy()
tmp["Decade Label"] = ((tmp["Start Year"] // 10) * 10).astype(str) + "s"

rows = []
for decade, group in tmp.groupby("Decade Label"):
   winners = group["Winner"].value_counts()
   rows.append({
       "Decade": decade,
       "Seasons": len(group),
       "Unique Winners": group["Winner"].nunique(),
       "Most Successful": f"{winners.index[0]} ({winners.iloc[0]})",
       "Unique Countries (Winners)": group["Winner Country"].nunique(),
   })
pd.DataFrame(rows).style.hide(axis="index")
"""),
       md("## Big 5 Presence in the Last Four"),
       code("""
country_cols = ["Winner Country", "Runner-Up Country",
               "Semi-Finalist 1 Country", "Semi-Finalist 2 Country"]
presence = {}
for country in ["England", "Spain", "Germany", "Italy", "France"]:
   in_top4 = (cl_df[country_cols] == country).sum(axis=1)
   presence[country] = {
       "Total Top-4 Appearances": int(in_top4.sum()),
       "Winners": int((cl_df["Winner Country"] == country).sum()),
       "Finalists": int(((cl_df["Winner Country"] == country) |
                         (cl_df["Runner-Up Country"] == country)).sum()),
   }

presence_df = pd.DataFrame(presence).T
presence_df.index.name = "Country"
presence_df.sort_values("Total Top-4 Appearances", ascending=False)
"""),
       md("""
## Conclusions

1. **The last four is a near-closed shop.** Twelve clubs fill about three-quarters
  of the places, and since 2005/06 only one club from outside the Big 5 (Ajax, 2018/19)
  has got there.
2. **Real Madrid are the outlier.** Nine titles in 33 seasons: dominant even within
  the dominant group.
3. **Country diversity has narrowed.** The 1990s averaged 3.75 countries in the last
  four; every decade since has averaged about 3.
4. **The feedback loop is a hypothesis, not yet a measurement.** These results are
  consistent with CL revenue entrenching domestic leaders, but linking CL income to
  the domestic gaps in notebooks 01-06 needs revenue data this notebook doesn't use.

---

*This notebook connects to the domestic league analysis in notebooks 01-06.*
       """),
   ]
   write_notebook(NOTEBOOKS_DIR / "07_champions_league.ipynb", cells)


def main():
   if "--test" in sys.argv:
       print("Running test suite first...\n")
       r = subprocess.run([sys.executable, "test_suite.py"])
       if r.returncode != 0:
           print("\nTests failed. Aborting notebook generation.")
           sys.exit(1)
       print()

   print("Generating notebooks in ./notebooks/ ...")
   build_premier_league()
   build_bundesliga()
   build_la_liga()
   build_ligue_1()
   build_serie_a()
   build_comparison()
   build_champions_league()
   print("\nDone. Open notebooks/ in Jupyter.")


if __name__ == "__main__":
   main()