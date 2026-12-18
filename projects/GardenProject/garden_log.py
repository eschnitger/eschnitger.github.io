"""
garden_log.py . reads garden_log.csv, the record of what you actually did

Parsing and checking only. garden_data turns the rows into plantings and
blends them with the plan. Lines starting with # are ignored, so the CSV
can carry its own instructions.

   python garden_log.py          # print the parsed rows and any problems
"""

import csv
import datetime as dt
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PATH = os.path.join(HERE, "garden_log.csv")

FIELDS = ["date", "plot", "row", "action", "crop", "variety", "count",
         "setting", "value", "note"]
ACTIONS = ("plant", "pull", "skip", "rachio", "note")
PLOTS = ("L1", "L2", "M", "S", "annex")
# Bed rows are the drip lines. Row 1 is the north edge (the trellis side) of
# a bed; in the annex it is the line nearest Bed M.
ROW_COUNT = {"L1": 4, "L2": 4, "M": 5, "S": 4, "annex": 8}
STATION_OF = {"L1": 1, "L2": 1, "M": 2, "S": 3, "annex": 5}
SETTINGS = {"kc": "Crop Coefficient", "root_depth": "Root Depth",
           "depletion": "Allowed Depletion"}


def _plot(raw):
   """Case-insensitive plot name, so 'm' and 'Annex' both work."""
   for p in PLOTS:
       if raw.strip().lower() == p.lower():
           return p
   return None


def _bed_rows(raw, plot):
   """Bed rows from text like '2', '1 3', '1,3' or '1-3', as a sorted tuple.
   None for blank (the whole plot); ValueError if it makes no sense."""
   if not raw:
       return None
   if not re.fullmatch(r"\d+(\s*-\s*\d+)?([\s,;+&]+\d+(\s*-\s*\d+)?)*", raw):
       raise ValueError(raw)
   got = set()
   for a, b in re.findall(r"(\d+)(?:\s*-\s*(\d+))?", raw):
       got |= set(range(int(a), int(b or a) + 1))
   if not got or min(got) < 1 or max(got) > ROW_COUNT[plot]:
       raise ValueError(raw)
   return tuple(sorted(got))


def load(path=DEFAULT_PATH):
   """Returns (rows, problems). Each row is a dict with typed fields and
   its line number; problems are readable strings naming the line."""
   rows, problems = [], []
   if not os.path.exists(path):
       return rows, problems
   with open(path, newline="") as f:
       numbered = [(n, line) for n, line in enumerate(f, start=1)
                   if line.strip() and not line.lstrip().startswith("#")]
   if not numbered:
       return rows, problems
   reader = csv.DictReader([line for _, line in numbered])
   missing = [c for c in ("date", "plot", "action") if c not in
              (reader.fieldnames or [])]
   if missing:
       problems.append(f"header is missing {', '.join(missing)}; expected "
                       f"{','.join(FIELDS)}")
       return rows, problems

   for (lineno, _), raw in zip(numbered[1:], reader):
       r = {k: (raw.get(k) or "").strip() for k in FIELDS}

       def bad(msg):
           problems.append(f"line {lineno}: {msg}")

       try:
           date = dt.date.fromisoformat(r["date"])
       except ValueError:
           bad(f"date '{r['date']}' is not YYYY-MM-DD, row skipped")
           continue
       action = r["action"].lower()
       if action not in ACTIONS:
           bad(f"action '{r['action']}' is not one of {', '.join(ACTIONS)}, "
               f"row skipped")
           continue
       row = dict(line=lineno, date=date, action=action,
                  crop=r["crop"].lower(), variety=r["variety"],
                  note=r["note"], count=None, plot=None, rows=None, station=None,
                  setting=None, value=None)

       if action == "rachio":
           p = _plot(r["plot"])
           if p:
               row["plot"], row["station"] = p, STATION_OF[p]
           elif r["plot"].isdigit() and int(r["plot"]) in STATION_OF.values():
               row["station"] = int(r["plot"])
           else:
               bad(f"rachio row needs a station (1, 2, 3 or 5) or a plot, got "
                   f"'{r['plot']}', row skipped")
               continue
           setting = r["setting"].lower().replace(" ", "_")
           if setting not in SETTINGS:
               bad(f"setting '{r['setting']}' is not one of "
                   f"{', '.join(SETTINGS)}, row skipped")
               continue
           row["setting"] = setting
           if r["value"].lower() == "auto":
               row["value"] = None          # hand the setting back
           else:
               try:
                   row["value"] = float(r["value"])
               except ValueError:
                   bad(f"value '{r['value']}' is not a number or 'auto', "
                       f"row skipped")
                   continue
           rows.append(row)
           continue

       p = _plot(r["plot"])
       if action != "note" and p is None:
           bad(f"plot '{r['plot']}' is not one of {', '.join(PLOTS)}, "
               f"row skipped")
           continue
       row["plot"] = p
       row["station"] = STATION_OF.get(p)
       if p:
           try:
               row["rows"] = _bed_rows(r["row"], p)
           except ValueError:
               bad(f"bed row '{r['row']}' is not in {p}, which has rows 1 to "
                   f"{ROW_COUNT[p]}; entry skipped")
               continue
       if action in ("plant", "skip") and not row["crop"]:
           bad(f"{action} row has no crop, row skipped")
           continue
       if r["count"]:
           try:
               row["count"] = int(r["count"])
           except ValueError:
               bad(f"count '{r['count']}' is not a whole number, ignored")
       rows.append(row)

   rows.sort(key=lambda r: (r["date"], r["line"]))
   return rows, problems


def main():
   rows, problems = load()
   for r in rows:
       what = r["crop"] or r["setting"] or ""
       where = str(r["plot"] or r["station"])
       if r["rows"]:
           where += " r" + ",".join(map(str, r["rows"]))
       print(f'{r["date"]}  {r["action"]:6} {where:10}'
             f' {what:16} {r["variety"]:18} {r["count"] or "":>4} '
             f'{"" if r["value"] is None else r["value"]}  {r["note"]}')
   for p in problems:
       print("PROBLEM", p)
   if not rows and not problems:
       print("garden_log.csv has no entries yet; the plan is used throughout")


if __name__ == "__main__":
   main()
