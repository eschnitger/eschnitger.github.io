# Garden plan — Altadena, zone 10b

Three raised beds (L split into L1/L2, M, S) on a four-year rotation grouped
by water need, and a fixed 8 x 20 ft vine annex. Drip rates and run times are derived from measured lateral spacing.

| File | Holds |
|---|---|
| `garden_data.py` | Everything you edit: bed geometry, rotation, water targets, varieties, layouts, task calendar |
| `garden_sheets.py` | Drawing only; every number comes from `garden_data` |
| `garden_log.csv` | What you actually did: plantings, pulls, your own Rachio changes |
| `garden_log.py` | Reads and checks the log |
| `garden_reminders.py` | Adds a year's tasks and Rachio changes to Apple Reminders |
| `webapp.py` | Bridge for the web page: runs the model in the browser (Pyodide) and returns JSON |
| `index.qmd` | The project page on the site, an in-browser planner with its own log |

```bash
pip install matplotlib
python garden_data.py             # summary table
python garden_data.py --tasks 1   # year-one task list
python garden_data.py --rachio 1  # year-one Rachio settings and edit log
python garden_data.py --actual    # plan versus the log, re-planned rotation
python garden_data.py --crops     # crop names the log understands
python garden_sheets.py --scale-denom 16   # PDF + PNG/SVG into garden_out/
```

## Plan plus reality

Log what you really do in `garden_log.csv` (instructions are at the top of
the file). Every sheet and command then blends it with the plan:

- A plot you never log follows the plan.
- A `skip` row drops one planned crop you never planted (say, the winter
  cover) and leaves the rest of that plot on the plan.
- In a plot you do log, your crops, dates, counts and varieties replace
  the plan's.
- For a mixed bed, put each crop in its `row` (a drip line; row 1 is the
  north edge). The entry replaces the plan in that row only, and the plot's
  rotation family is whichever holds the most rows.
- Water demand follows each crop's age, so a late planting peaks late, and
  the Rachio edit list and ball valves move with it.
- A Rachio setting you log stays yours until you log `auto`.
- If a plot ends up growing a different family, later years of the rotation
  are re-planned. Sheet `07_plan_vs_actual` shows what changed.

## On the website

`index.qmd` is the project page. It loads `garden_data.py`, `garden_log.py`
and `webapp.py` into the browser with Pyodide, so the page runs the same
model. Its log is kept in the visitor's browser (download and load it as
`garden_log.csv`), so nothing logged there is published. Render it with
`quarto render projects/GardenProject/index.qmd` from the site root.

## Apple Reminders

On a Mac:

    python3 garden_reminders.py 1 --dry-run   # list what would be added
    python3 garden_reminders.py 1             # add them to the "Garden" list

It adds each task and Rachio change, due at 9 AM on its day, and skips
dates already past (`--all` keeps them). Each reminder's notes end with a
`garden-id:` line, so a second run adds only what is new or moved. It never
deletes anything. The first run asks for permission to use Reminders.

On the website, the Tasks tab has an "Add to Reminders" button for iPhone,
iPad or Mac. It copies the same list and runs a shortcut named
"Garden Reminders", which you make once (the steps are on the page).

`garden_out/` is generated and not tracked.

`archive/` keeps superseded versions: the original single-file `main.py`,
the first standalone `schematic.py` (0.5 gph assumptions, out of date), and
`generalized/`, a config-driven version (`garden.json` + solvers) that was
set aside in favour of the fixed script.
