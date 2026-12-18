"""
webapp.py . the bridge between garden_data and the browser page

The project page runs this file in the browser with Pyodide. It never
changes the model: it writes the visitor's log to garden_log.csv inside
the browser's private file system, reloads garden_data so the log is
blended in, and hands back plain JSON for the page to draw.

   python webapp.py 1     # print year one's JSON, for checking locally
"""

import importlib
import json
import os
import sys

import garden_data
import garden_log

HERE = os.path.dirname(os.path.abspath(__file__))


def set_log(csv_text):
   """Replace the log and rebuild the model around it. Returns the
   problems found while reading it."""
   with open(os.path.join(HERE, "garden_log.csv"), "w") as f:
       f.write(csv_text)
   importlib.reload(garden_log)
   importlib.reload(garden_data)
   # Loaded only when the Reminders button asks, so a browser still showing
   # an older copy of the page (which never fetched that file) keeps working.
   if "garden_reminders" in sys.modules:
      importlib.reload(sys.modules["garden_reminders"])
   return [t for _, kind, t in garden_data.actual_report()
           if kind == "problem"]


def _zone(st, year):
   G = garden_data
   z = G.rachio_zone(st, year)
   months = []
   for mo in z["months"]:
       if not mo["on"]:
           months.append(dict(on=False))
           continue
       days, mins = mo["run"]
       months.append(dict(on=True, kc=round(mo["kc"], 2),
                          ideal=round(mo["ideal"], 2), rd=mo["rd"],
                          mad=mo["mad"], days=round(days, 1), mins=mins,
                          every=G.every_text(days),
                          fams=mo["fams"], own=sorted(mo["own"])))
   return dict(station=st, label=z["label"], rate=z["rate"], area=z["area"],
               families=z["families"], months=months)


def state(year):
   """Everything the page shows for one rotation year, as a JSON string."""
   G = garden_data
   year = int(year)
   plots = G.PLOT_ORDER + ["annex"]
   growing = {}
   for k in plots:
       growing[k] = [dict(crop=p["crop"], start=p["start"].isoformat(),
                          end=p["end"].isoformat(), source=p["source"],
                          variety=p["variety"], count=p["count"],
                          rows="" if not p["rows"] or
                          p["rows"] == G.all_rows(k)
                          else G.rows_text(p["rows"]),
                          family=G.CROP[p["crop"]]["family"])
                     for p in G.timeline(k)
                     if p["start"] <= G.year_end(year)
                     and p["end"] >= G.year_start(year)]
   out = dict(
       year=year,
       years=G.ROTATION_YEARS,
       months=G.MONTHS,
       year_start=G.year_start(year).isoformat(),
       year_end=G.year_end(year).isoformat(),
       plots=G.PLOT_ORDER,
       plot_names={k: v["name"] for k, v in G.PLOTS.items()},
       rotation={y: G.ROTATION[y] for y in G.ROTATION},
       rotation_plan={y: G.ROTATION_PLAN[y] for y in G.ROTATION_PLAN},
       family_label=G.FAMILY_LABEL,
       family_colour=G.FAMILY_COLOUR,
       notes=[dict(year=y, kind=k, text=t) for y, k, t in G.actual_report()],
       zones=[_zone(st, year) for st in (1, 2, 3, 5)],
       edits=[dict(date=d.isoformat(), station=st, what=w, why=y)
              for d, st, w, y in G.rachio_edits(year)],
       valves=G.valves(year),
       valve_notes={str(k): v for k, v in G.valve_notes(year).items()},
       tasks=G.tasks(year),
       growing=growing,
       setup=[dict(setting=a, value=b, why=c) for a, b, c in G.RACHIO_GLOBAL],
       stations=[dict(station=st, label=G.STATION_LABEL[st],
                      rate=G.plot_rate(G.station_plots(st)[0]),
                      area=round(sum(G.area_sqft(G.ANNEX if k == "annex"
                                                 else G.PLOTS[k])
                                     for k in G.station_plots(st))))
                 for st in (1, 2, 3, 5)],
       awc=G.RACHIO_AWC, eff=G.RACHIO_EFF,
       log_rows=len(G.LOG_ROWS), plantings=len(G.LOG_PLANTINGS),
   )
   return json.dumps(out)


def crops():
   """Crop names the log understands, grouped by family, for the form."""
   G = garden_data
   groups = {}
   for name, c in G.CROP.items():
       groups.setdefault(c["family"], []).append(name)
   return json.dumps(dict(groups=groups, aliases=sorted(G.ALIASES),
                          rows=garden_log.ROW_COUNT))




def reminders(year, since=""):
   """The year's reminders as JSON, for the page's "Add to Reminders"
   button: the same list garden_reminders.py adds on a Mac."""
   import datetime as dt
   import garden_reminders
   day = dt.date.fromisoformat(since) if since else None
   rows = garden_reminders.items(year, day)
   for r in rows:   # a form the Shortcuts app reads as a date and time
      d = dt.date.fromisoformat(r["due"])
      r["alert"] = f"{d:%B} {d.day}, {d.year} at 9:00 AM"
   return json.dumps(dict(list=garden_reminders.LIST, items=rows))


if __name__ == "__main__":
   print(json.dumps(json.loads(state(sys.argv[1] if len(sys.argv) > 1
                                     else 1)), indent=1)[:3000])
