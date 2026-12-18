"""
garden_data.py . Altadena CA . zone 10b

Everything you would ever edit: bed geometry, varieties, water targets,
the rotation, and the task calendar. No drawing code. Runnable on its
own for a terminal check:

   python garden_data.py            # summary
   python garden_data.py --tasks 1  # year one task list

Beds: L is 51 x 144, split at 72 into L1 and L2 on ONE solenoid with two
manual ball valves. M is 56.5 x 116 with FIVE laterals. S is 53 x 79.
Annex is 96 x 240 of open ground north of M, outside the rotation.
Emitters are 0.598 gph (metric 2.26 L/h) at 12 in along every lateral.
"""

import argparse
import datetime as dt
import math
import re
from functools import lru_cache
from itertools import permutations

import garden_log

GAL_CU_IN = 231.0          # 1 US gallon in cubic inches
EMITTER_GPH = 0.598
EMITTER_SPACING = 12.0
TRAY_YIELD = 0.75          # germination is never total; thin ruthlessly

MONTHS = ["Oct", "Nov", "Dec", "Jan", "Feb", "Mar",
         "Apr", "May", "Jun", "Jul", "Aug", "Sep"]

# ======================================================================
# 1. GEOMETRY
#     Lateral positions are measured, not assumed, and the application
#     rate is derived from them. Bed M carries five laterals at 11 in,
#     so it applies water FASTER than the others and wants shorter runs.
# ======================================================================

PLOTS = {
   "L1": dict(name="Bed L, north half", bed="Bed L", width=51.0, length=72.0,
              geom="Lhalf", station=1, offset=0,
              laterals=[7.5, 19.5, 31.5, 43.5]),
   "L2": dict(name="Bed L, south half", bed="Bed L", width=51.0, length=72.0,
              geom="Lhalf", station=1, offset=72,
              laterals=[7.5, 19.5, 31.5, 43.5]),
   "M":  dict(name="Bed M", bed="Bed M", width=56.5, length=116.0,
              geom="M", station=2, offset=0,
              laterals=[6.25, 17.25, 28.25, 39.25, 50.25]),
   "S":  dict(name="Bed S", bed="Bed S", width=53.0, length=79.0,
              geom="S", station=3, offset=0,
              laterals=[7.75, 20.25, 32.75, 45.25]),
}
PLOT_ORDER = ["L1", "L2", "M", "S"]

ANNEX = dict(name="Vine annex", width=96.0, length=240.0, station=5,
            laterals=[6 + 12 * i for i in range(8)])

# Station 4 is unused: the annex is on 5.
STATION_LABEL = {1: "Bed L (L1 + L2)", 2: "Bed M", 3: "Bed S", 5: "annex"}


def emitters_for(length):
   n = max(1, int((length - EMITTER_SPACING) // EMITTER_SPACING) + 1)
   return [EMITTER_SPACING / 2 + i * EMITTER_SPACING for i in range(n)]


def grid_for(plot):
   """Emitter positions, flow and application rate from the laterals."""
   lat = plot["laterals"]
   em = emitters_for(plot["length"])
   spacing = (lat[1] - lat[0]) if len(lat) > 1 else plot["width"]
   cell = spacing * EMITTER_SPACING
   rate = EMITTER_GPH * GAL_CU_IN / cell
   n = len(lat) * len(em)
   return dict(laterals=lat, emitters=em, count=n,
               lateral_spacing=round(spacing, 2),
               gph=round(n * EMITTER_GPH, 1), rate=round(rate, 2),
               min_quarter=round(15 / rate), min_one=round(60 / rate))


GRIDS = {k: grid_for(v) for k, v in PLOTS.items()}
GRIDS["annex"] = grid_for(ANNEX)


def area_sqft(plot):
   return plot["width"] * plot["length"] / 144.0


# ======================================================================
# 2. ROTATION AND VALVES
# ======================================================================

ROTATION = {
   1: {"L1": "nightshade", "L2": "allium", "M": "cucurbit", "S": "brassica"},
   2: {"L1": "allium", "L2": "cucurbit", "M": "brassica", "S": "nightshade"},
   3: {"L1": "cucurbit", "L2": "brassica", "M": "nightshade", "S": "allium"},
   4: {"L1": "brassica", "L2": "nightshade", "M": "allium", "S": "cucurbit"},
}
ROTATION_YEARS = {1: "Oct 2026 to Sep 2027", 2: "Oct 2027 to Sep 2028",
                 3: "Oct 2028 to Sep 2029", 4: "Oct 2029 to Sep 2030"}

FAMILY_LABEL = {"nightshade": "Tomatoes + peppers",
               "cucurbit": "Cucumbers + squash",
               "brassica": "Kale, spinach + greens",
               "allium": "Legumes, alliums, roots"}
FAMILY_COLOUR = {"nightshade": "#c0504d", "cucurbit": "#e0b13a",
                "brassica": "#5c8a6a", "allium": "#b9a06a"}
FREQ_CLASS = {"nightshade": "deep", "allium": "deep",
             "cucurbit": "medium", "brassica": "shallow"}

# Ball valves on Bed L are no longer a table: valves() and zone_events()
# in section 8 work them out from what is actually growing in each half.


def plot_of(year, family):
   for k in PLOT_ORDER:
       if ROTATION[year][k] == family:
           return k
   return None


# ======================================================================
# 3. WATER, FROM WHAT IS ACTUALLY GROWING
#     Demand is worked out day by day from the crops in each plot and
#     their AGE, so a tomato planted two weeks late simply peaks two weeks
#     later. Each crop carries the standard four stage crop coefficient
#     curve (FAO 56: initial, development, mid season, late), and a plot's
#     coefficient on a given day is that of its thirstiest crop.
#
#     GARDEN_KC scales the field values down for drip under mulch, which
#     wets a fraction of the surface and loses little to evaporation. It is
#     calibrated so the planned garden lands close to the hand-set targets
#     this file used before.
#
#     Reference ET is the long-term CIMIS zone 9 average, an estimate only.
#     Rachio uses its own live weather; the numbers here size the settings
#     and predict a typical month.
# ======================================================================

# Reference ET, inches per month, Oct first. CIMIS zone 9 averages.
ETO_MONTH = [3.72, 2.40, 1.86, 2.17, 2.80, 4.03,
            4.80, 5.58, 6.30, 6.51, 6.20, 4.80]
DAYS = [31, 30, 31, 31, 28, 31, 30, 31, 30, 31, 31, 30]
ETO_WEEK = [e / d * 7 for e, d in zip(ETO_MONTH, DAYS)]
GARDEN_KC = 0.75
KC_ON = 0.05              # below this a plot is treated as empty


def _c(family, kc, days, slot=None, succession=False, irrigate=True):
   return dict(family=family, kc=kc, days=days, slot=slot,
               succession=succession, irrigate=irrigate)


# name: family for rotation, (Kc initial, mid, end), (days initial,
# development, mid, late), map slot. "succession" crops are resown every
# few weeks, so the row sits at an average coefficient for its whole span.
# Rain-fed winter covers carry irrigate=False and never call for water.
CROP = {
   "tomato":          _c("nightshade", (.60, 1.15, .80), (30, 40, 45, 30), "tom"),
   "pepper":          _c("nightshade", (.60, 1.05, .90), (30, 35, 40, 20), "pep"),
   "eggplant":        _c("nightshade", (.60, 1.05, .90), (30, 40, 40, 20), "pep"),
   "tomatillo":       _c("nightshade", (.60, 1.10, .80), (30, 40, 40, 25), "tom"),
   "okra":            _c("other",      (.50, 1.00, .80), (20, 30, 50, 30), "pep"),
   "basil":           _c("companion",  (.60, .90, .90), (20, 30, 60, 30), "herb"),
   "marigold":        _c("companion",  (.60, .90, .80), (20, 30, 90, 30), "herb"),
   "cucumber":        _c("cucurbit",   (.60, 1.00, .75), (20, 30, 40, 15), "cuc"),
   "summer squash":   _c("cucurbit",   (.50, .95, .75), (25, 35, 25, 15), "sq"),
   "mini pumpkin":    _c("cucurbit",   (.50, 1.00, .80), (20, 30, 30, 20), "mini"),
   "carving pumpkin": _c("cucurbit",   (.50, 1.00, .80), (25, 35, 35, 25)),
   "winter squash":   _c("cucurbit",   (.50, 1.00, .80), (25, 35, 35, 25), "sq"),
   "watermelon":      _c("cucurbit",   (.40, 1.00, .75), (20, 30, 30, 30)),
   "cantaloupe":      _c("cucurbit",   (.50, .85, .60), (25, 35, 40, 20)),
   "kale":            _c("brassica",   (.70, 1.05, .95), (30, 45, 60, 30), "big"),
   "collards":        _c("brassica",   (.70, 1.05, .95), (30, 45, 60, 30), "big"),
   "broccoli":        _c("brassica",   (.70, 1.05, .95), (35, 45, 40, 15), "big"),
   "broccolini":      _c("brassica",   (.70, 1.05, .95), (35, 45, 40, 15), "big"),
   "cauliflower":     _c("brassica",   (.70, 1.05, .95), (35, 50, 40, 15), "big"),
   "cabbage":         _c("brassica",   (.70, 1.05, .95), (40, 60, 50, 15), "big"),
   "kohlrabi":        _c("brassica",   (.70, 1.05, .95), (20, 30, 20, 10), "big"),
   "turnip":          _c("brassica",   (.50, 1.00, .80), (15, 25, 20, 10)),
   "spinach":         _c("brassica",   (.70, 1.00, .95), (20, 20, 15, 5), "spin", True),
   "lettuce":         _c("brassica",   (.70, 1.00, .95), (20, 30, 15, 10), "grn", True),
   "asian greens":    _c("brassica",   (.70, 1.00, .95), (15, 20, 15, 5), "grn", True),
   "arugula":         _c("brassica",   (.70, 1.00, .95), (15, 20, 15, 5), "grn", True),
   "cilantro":        _c("brassica",   (.70, 1.00, .95), (15, 20, 15, 5), "grn", True),
   "chard":           _c("brassica",   (.70, 1.00, .90), (20, 30, 60, 30), "grn"),
   "malabar spinach": _c("other",      (.60, 1.00, .90), (30, 30, 60, 30)),
   "garlic":          _c("allium",     (.70, 1.00, .70), (40, 60, 80, 30), "garlic"),
   "onion":           _c("allium",     (.70, 1.05, .75), (30, 50, 70, 30), "onion"),
   "leek":            _c("allium",     (.70, 1.00, 1.00), (30, 50, 60, 20), "onion"),
   "shallot":         _c("allium",     (.70, 1.05, .75), (30, 50, 70, 30), "onion"),
   "snap pea":        _c("allium",     (.50, 1.15, 1.10), (25, 30, 30, 20), "pea"),
   "fava bean":       _c("allium",     (.50, 1.15, 1.10), (30, 40, 50, 20), "pea"),
   "bush bean":       _c("allium",     (.50, 1.05, .90), (20, 30, 30, 10)),
   "pole bean":       _c("allium",     (.50, 1.05, .90), (20, 30, 40, 20), "pea"),
   "carrot":          _c("allium",     (.70, 1.05, .95), (20, 30, 30, 20), "root", True),
   "radish":          _c("allium",     (.70, .90, .85), (5, 10, 15, 5), "root", True),
   "beet":            _c("allium",     (.50, 1.05, .95), (15, 25, 20, 10), "root"),
   "sweet potato":    _c("allium",     (.50, 1.15, .65), (20, 30, 50, 30)),
   "sweet corn":      _c("other",      (.30, 1.15, 1.05), (20, 25, 25, 10)),
   "winter cover":    _c("cover",      (.50, 1.00, .80), (20, 40, 30, 10),
                         irrigate=False),
   "buckwheat":       _c("cover",      (.40, 1.00, .80), (10, 15, 10, 5)),
   "cowpea":          _c("cover",      (.40, 1.00, .60), (20, 30, 30, 20)),
}
ALIASES = {"tomatoes": "tomato", "peppers": "pepper", "pea": "snap pea",
          "peas": "snap pea", "beans": "bush bean", "bean": "bush bean",
          "corn": "sweet corn", "pumpkin": "carving pumpkin",
          "squash": "summer squash", "zucchini": "summer squash",
          "greens": "asian greens", "cover crop": "winter cover",
          "cover": "winter cover", "melon": "cantaloupe",
          "cucumbers": "cucumber", "onions": "onion", "carrots": "carrot"}
ROT_FAMILIES = ("nightshade", "cucurbit", "brassica", "allium")


def crop_name(raw):
   """Catalogue name for what you typed, or None."""
   raw = raw.strip().lower()
   if raw in CROP:
       return raw
   if raw in ALIASES:
       return ALIASES[raw]
   for cut in ("es", "s"):
       if raw.endswith(cut) and raw[:-len(cut)] in CROP:
           return raw[:-len(cut)]
   return None


def kc_at(name, age):
   """Garden crop coefficient for a crop `age` days after it went in."""
   c = CROP[name]
   ini, mid, end = c["kc"]
   a, b, m_, l = c["days"]
   if age < 0:
       return 0.0
   if c["succession"]:
       k = (ini + mid) / 2
   elif age < a:
       k = ini
   elif age < a + b:
       k = ini + (mid - ini) * (age - a) / b
   elif age < a + b + m_:
       k = mid
   elif age < a + b + m_ + l:
       k = mid + (end - mid) * (age - a - b - m_) / l
   else:
       k = end
   return k * GARDEN_KC


# What each family's plot grows through its rotation year, as (crop,
# start, end). Dates are (month, day) within the rotation year, which runs
# Oct to Sep; a third number shifts whole years, so (9, 15, -1) is the
# September before the year begins and (10, 31, 1) the October after.
PROGRAM = {
   "nightshade": [("winter cover", (11, 10), (2, 15)),
                  ("tomato", (3, 15), (10, 31, 1)),
                  ("pepper", (4, 10), (11, 30, 1)),
                  ("basil", (4, 10), (10, 31, 1)),
                  ("marigold", (4, 10), (11, 30, 1))],
   "cucurbit":   [("winter cover", (11, 10), (2, 15)),
                  ("cucumber", (5, 1), (8, 15)),
                  ("cucumber", (6, 15), (9, 30)),
                  ("summer squash", (5, 1), (7, 10)),
                  ("mini pumpkin", (7, 1), (10, 25, 1))],
   "brassica":   [("lettuce", (10, 1), (4, 30)),
                  ("asian greens", (10, 1), (4, 30)),
                  ("spinach", (10, 15), (3, 15)),
                  ("kale", (10, 20), (5, 25)),
                  ("broccoli", (10, 20), (4, 15)),
                  ("cauliflower", (10, 20), (3, 15)),
                  ("buckwheat", (5, 25), (7, 5)),
                  ("cowpea", (7, 5), (10, 25, 1))],
   "allium":     [("carrot", (9, 15, -1), (5, 10)),
                  ("radish", (9, 15, -1), (3, 31)),
                  ("garlic", (10, 25), (5, 10)),
                  ("snap pea", (10, 25), (3, 20)),
                  ("onion", (11, 15), (5, 10)),
                  ("bush bean", (3, 20), (5, 10)),
                  ("sweet potato", (6, 1), (10, 15, 1))],
   "annex":      [("sweet corn", (4, 15), (7, 31)),
                  ("watermelon", (5, 1), (9, 15)),
                  ("cantaloupe", (5, 1), (8, 31)),
                  ("carving pumpkin", (7, 1), (10, 25, 1)),
                  ("winter cover", (11, 5), (2, 28))],
}

# Effective root depth (inches) and allowed depletion (%) by family. Root
# depth is the knob for how much each Rachio run puts down: these are
# sized so summer runs land 2 to 3 days apart. Drip wets a narrow column,
# so real roots reaching deeper does not change the number.
RD = {"nightshade": 5.5, "cucurbit": 6.5, "brassica": 3.5, "allium": 4.5,
     "other": 5.0, "companion": 5.0, "cover": 4.5}
RD_ANNEX = 6.5
MAD = {"nightshade": 50, "cucurbit": 45, "brassica": 40, "allium": 50,
      "other": 50, "companion": 50, "cover": 50}
FREQ = {"deep":    [2, 1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 2],
       "medium":  [2, 1, 1, 1, 1, 1, 3, 3, 3.5, 3.5, 3.5, 3],
       "shallow": [3, 2, 1, 1, 1, 2, 3, 4, 1, 1, 1, 3]}
FREQ_OF = {"nightshade": "deep", "allium": "deep", "cucurbit": "medium",
          "brassica": "shallow", "other": "medium", "companion": "deep",
          "cover": "medium"}



def year_start(year):
   return dt.date(2025 + year, 10, 1)


def year_end(year):
   return dt.date(2026 + year, 9, 30)


def ydate(year, month, day, shift=0):
   """Calendar date of (month, day) in rotation year `year`: Oct to Dec
   fall in its first calendar year, Jan to Sep in the second."""
   return dt.date(2025 + year + (0 if month >= 10 else 1) + shift,
                  month, day)


def month_start(year, i):
   mo = (i + 9) % 12 + 1
   return ydate(year, mo, 1)


def month_end(year, i):
   nxt = month_start(year, i + 1) if i < 11 else year_end(year) + \
       dt.timedelta(days=1)
   return nxt - dt.timedelta(days=1)


def rot_year(d):
   """Rotation year a planting belongs to. The boundary is Sep 1, so a
   September sowing counts toward the season it is for."""
   return d.year - 2026 + (1 if d.month >= 9 else 0)


def station_plots(station):
   if station == 5:
       return ["annex"]
   return [k for k in PLOT_ORDER if PLOTS[k]["station"] == station]


def plot_rate(key):
   return GRIDS[key]["rate"]


def envelope(scheds):
   """Shared valve: higher frequency, longer event, zeroes ignored so an
   empty half cannot silence a growing one."""
   out = []
   for i in range(12):
       c = [s[i] for s in scheds if s[i][0] > 0] or [(0, 0)]
       out.append((max(x[0] for x in c), max(x[1] for x in c)))
   return out


def plot_schedule(key, year):
   """(events per week, minutes) by month for one plot, no rain: the
   targets sheet and the Fixed schedule fallback."""
   out = []
   for i, mo in enumerate(plot_months(key, year)):
       if not mo["on"]:
           out.append((0, 0))
           continue
       ev = FREQ[FREQ_OF.get(mo["family"], "medium")][i]
       inches = ETO_WEEK[i] * mo["kc"]
       out.append((ev, max(1, round(inches / ev / plot_rate(key) * 60))))
   return out


def station_schedule(station, year):
   scheds = [plot_schedule(k, year) for k in station_plots(station)]
   return envelope(scheds) if len(scheds) > 1 else scheds[0]


def freq_label(ev):
   if ev == 3.5:
       return "every 2nd day"
   if abs(ev - 2.33) < .05:
       return "every 3rd day"
   return f"{ev:g} x week"


# ======================================================================
# 3b. RACHIO
#     Flex Daily never takes minutes. It keeps a moisture balance for each
#     zone: every day it debits reference ET x crop coefficient, credits
#     rain, and runs the zone once the debit reaches
#         root depth x available water x allowed depletion,
#     refilling exactly that much at nozzle rate x efficiency. So the
#     model sets those numbers from what is growing, and you never type
#     minutes. Anything you change yourself goes in garden_log.csv as a
#     rachio row, and the model stops suggesting over it until you hand
#     it back with value auto.
# ======================================================================

RACHIO_AWC = 0.15      # Soil Type "Loam"; a compost-rich bed mix acts like it
RACHIO_EFF = 0.90      # pressure compensating drip, Rachio's "Efficiency"
KC_SPAN = 0.20         # months whose ideal coefficients sit this close share one
GAP_DAYS = 5           # shorter empty spells do not take a zone off schedule

RACHIO_GLOBAL = [
   ("Schedules", "2: Flex Daily for stations 1-3, a second Flex Daily "
    "for the annex",
    "the annex goes dormant Nov to Apr, so it gets its own schedule"),
   ("Start time", "4:30 am, stations in sequence",
    "finishes before 7, foliage dry by sunrise"),
   ("Vegetation Type", "Vegetable Garden, then override the advanced "
    "values", "sets a starting point only"),
   ("Spray Head", "Drip Line, then override Nozzle Inches Per Hour",
    "the default drip rate is not your emitter grid"),
   ("Soil Type", f"Loam (Available Water {RACHIO_AWC})",
    "raised bed mix holds about as much as loam"),
   ("Exposure", "Full Sun on every zone",
    "the crop coefficients below already carry the site"),
   ("Slope", "Flat", "drip into mulch cannot run off"),
   ("Crop Coefficient mode", "Static (lock icon ON)",
    "Dynamic uses a summer vegetable curve; this garden grows in winter"),
   ("Smart Cycle", "Off", "cycle and soak exists for sprays on clay"),
   ("Wind skip", "Off if offered", "wind cannot drift buried emitters"),
   ("Freeze skip", "On", "harmless, and protects the fittings"),
]
SETTING_LABEL = {"kc": "Crop Coefficient", "root_depth": "Root Depth",
                "depletion": "Allowed Depletion"}


def flex_run(rd, mad, kc, rate, i):
   """(days between runs, minutes per run) for a typical day in month i."""
   if not kc:
       return None
   reservoir = rd * RACHIO_AWC * mad / 100
   days = reservoir / (ETO_WEEK[i] / 7 * kc)
   return days, max(1, round(reservoir / (rate * RACHIO_EFF) * 60))


def every_text(days):
   """Days between runs in words. A zone can only run on whole days, so an
   average of 3.7 means some gaps of 3 days and some of 4."""
   if days >= 9.95:
       return "rain only"
   lo = math.floor(days)
   if days - lo <= 0.15 or lo + 1 - days <= 0.15 or lo < 1:
       n = max(1, round(days))
       return "every day" if n == 1 else f"every {n} days"
   return f"every {lo}\u2013{lo + 1} days"


def overrides_at(station, when):
   """Settings you have taken over on this station as of a date."""
   state = {}
   for r in LOG_ROWS:
       if r["action"] == "rachio" and r["station"] == station \
               and r["date"] <= when:
           if r["value"] is None:
               state.pop(r["setting"], None)
           else:
               state[r["setting"]] = r["value"]
   return state


def _fmt_setting(key, v):
   return {"kc": f"Crop Coefficient {v:.2f}",
           "root_depth": f"Root Depth {v:g} in",
           "depletion": f"Allowed Depletion {v:g}%"}[key]


def _families_in(key, year, i, mo):
   """Families whose roots the zone must suit in month i. Normally the
   plot's main one; where you logged crops by row, every rotation family
   growing that month, so a row of kale is not left to dry out on a
   cucumber's deeper setting."""
   fams = {mo["family"]}
   if row_plantings(year, key):
       a, b = month_start(year, i), month_end(year, i)
       for p in timeline(key):
           c = CROP[p["crop"]]
           if c["irrigate"] and c["family"] in ROT_FAMILIES and \
                   (min(p["end"], b) - max(p["start"], a)).days >= GAP_DAYS:
               fams.add(c["family"])
   return fams


def rachio_zone(station, year):
   """Month by month Flex Daily settings for one station, with predicted
   runs. A shared solenoid takes the more demanding half: the higher crop
   coefficient and the shallower reservoir. Your own settings from the
   log replace the model's wherever they are in force."""
   keys = station_plots(station)
   rate = plot_rate(keys[0])
   area = sum(area_sqft(ANNEX if k == "annex" else PLOTS[k]) for k in keys)
   per_plot = {k: plot_months(k, year) for k in keys}
   months = []
   for i in range(12):
       live = [(k, per_plot[k][i]) for k in keys if per_plot[k][i]["on"]]
       if not live:
           months.append(dict(on=False, kc=None, ideal=None, rd=None,
                              mad=None, run=None, fams=[], own=set()))
           continue
       ideal = max(max(.10, round(mo["kc"] / .05) * .05) for _, mo in live)
       fams = {k: _families_in(k, year, i, mo) for k, mo in live}
       rd = min(RD_ANNEX if k == "annex" else min(RD[f] for f in fams[k])
                for k, _ in live)
       mad = min(MAD[f] for fs in fams.values() for f in fs)
       months.append(dict(on=True, ideal=ideal, rd=rd, mad=mad,
                          fams=sorted(set().union(*fams.values())),
                          own=set()))
   # Hold one coefficient across each run of months whose ideals stay
   # within KC_SPAN of each other, so the app is edited a few times a
   # year rather than monthly. A block also ends wherever the zone turns
   # on or off or its occupants change.
   i = 0
   while i < 12:
       if not months[i]["on"]:
           i += 1
           continue
       j, lo, hi = i, months[i]["ideal"], months[i]["ideal"]
       while j + 1 < 12 and months[j + 1]["on"] and \
               months[j + 1]["fams"] == months[i]["fams"]:
           nlo = min(lo, months[j + 1]["ideal"])
           nhi = max(hi, months[j + 1]["ideal"])
           if nhi - nlo > KC_SPAN + 1e-9:
               break
           j, lo, hi = j + 1, nlo, nhi
       kc = round((lo + hi) / 2 / 0.05) * 0.05
       for k in range(i, j + 1):
           months[k]["kc"] = kc
       i = j + 1
   # your own settings win, from the month you made them
   for i, mo in enumerate(months):
       if not mo["on"]:
           continue
       for key, v in overrides_at(station, month_end(year, i)).items():
           mo[{"kc": "kc", "root_depth": "rd", "depletion": "mad"}[key]] = v
           mo["own"].add(key)
       mo["run"] = flex_run(mo["rd"], mo["mad"], mo["kc"], rate, i)
   return dict(station=station, label=STATION_LABEL[station], rate=rate,
               area=round(area), shared=len(keys) > 1,
               families=sorted({f for mo in months for f in mo["fams"]}),
               months=months)


def _settings_text(mo, keys=("rd", "mad", "kc"), skip=()):
   names = {"rd": "root_depth", "mad": "depletion", "kc": "kc"}
   vals = {"rd": mo["rd"], "mad": mo["mad"], "kc": mo["kc"]}
   return [_fmt_setting(names[k], vals[k]) for k in keys
           if names[k] not in skip]


def rachio_edits(year):
   """Every change to make in the Rachio app during a rotation year, as
   (date, station, change, reason), in date order. Built from what is
   actually growing, so a late planting moves its own line."""
   out = []
   for st in (1, 2, 3, 5):
       z = rachio_zone(st, year)
       ms = z["months"]
       ev = zone_events(st, year)

       def held(d, mo):
           return mo["own"] | set(overrides_at(st, d))
       for d, kind, text in ev:
           if kind == "on":
               i = month_index(d)
               mo = ms[i] if ms[i]["on"] else next(
                   (m for m in ms[i:] if m["on"]), None)
               extra = _settings_text(mo, skip=held(d, mo)) if mo else []
               out.append((d, st, ", ".join([text] + extra),
                           " + ".join(mo["fams"]) if mo else ""))
           else:
               out.append((d, st, text, "nothing irrigated growing"
                           if kind == "off" else "which half is growing"))
       on_days = {d for d, kind, _ in ev if kind in ("on", "off")}
       for i, mo in enumerate(ms):
           if not mo["on"]:
               continue
           d = month_start(year, i)
           prev = ms[i - 1] if i else None
           if i == 0:
               if d in on_days:
                   continue
               bits = _settings_text(mo, skip=held(d, mo))
               why = "new rotation year: " + " + ".join(mo["fams"])
           elif prev is None or not prev["on"] or d in on_days:
               continue                      # the "add back" line covers it
           else:
               keys = [k for k in ("rd", "mad", "kc") if mo[k] != prev[k]]
               bits = _settings_text(mo, keys, skip=held(d, mo))
               why = " + ".join(mo["fams"])
           if bits:
               out.append((d, st, ", ".join(bits), why))
   # what you changed yourself, so the log reads complete
   for r in LOG_ROWS:
       if r["action"] == "rachio" and year_start(year) <= r["date"] <= \
               year_end(year):
           if r["value"] is not None:
               what = f'you set {_fmt_setting(r["setting"], r["value"])}'
           else:
               mo = rachio_zone(r["station"], year)["months"][
                   month_index(r["date"])]
               field = {"kc": "kc", "root_depth": "rd", "depletion": "mad"}
               v = mo.get(field[r["setting"]]) if mo["on"] else None
               what = (f'back to the model: '
                       f'{_fmt_setting(r["setting"], v)}' if v is not None
                       else f'you handed {SETTING_LABEL[r["setting"]]} back '
                       f'to the model')
           out.append((r["date"], r["station"], what,
                       r["note"] or "from your log"))
   out.sort(key=lambda r: (r[0], r[1]))
   return out


# ======================================================================
# 4. VARIETIES
#     Lists cycle, so slots are filled from the front. Put what you want
#     EVERY year first: a Bed L half offers only 6 tomato slots, so
#     entries 7 to 9 appear solely in the Bed M year.
# ======================================================================

TOMATOES = [("Big Beef", 18), ("Sungold", 18), ("Solar Fire", 15),
           ("Black Cherry", 18), ("Heatmaster", 15), ("Momotaro", 17),
           ("Jaune Flamme", 16), ("Black Krim", 17), ("Cherokee Purple", 18)]
PEPPERS = [("Jimmy Nardello", 11), ("jalapeno", 10), ("Corno di Toro", 11),
          ("serrano", 10), ("shishito", 11), ("padron", 11),
          ("poblano", 12), ("Aji Amarillo", 12)]
BRASSICAS = [("Lacinato kale", 12), ("Green Magic", 11), ("Snow Crown", 11),
            ("Dazzling Blue kale", 12), ("De Cicco", 11),
            ("Red Russian kale", 12), ("broccolini", 10),
            ("Redbor kale", 12), ("collards", 12), ("Green Magic", 11)]
CUCUMBERS = [("Calypso", 9), ("Excelsior", 9), ("Boston Pickling", 9),
            ("Marketmore 76", 9), ("Northern Pickling", 9)]
SQUASH = [("Dunja", 20), ("Success PM", 20)]
MINIS = [("Jack Be Little", 10), ("Baby Boo", 10)]
SPINACH = ["Space", "Corvair", "Regiment", "Red Kitten", "Bloomsdale"]
GREENS = ["lettuce", "mizuna", "Tokyo Bekana", "arugula", "cilantro",
         "Joi Choi", "Ruby Streaks"]

ROW_SEED = dict(garlic="California Early and Lorz Italian, softneck",
               onion="Texas Early Grano 502 and Red Creole, short day",
               pea="Super Sugar Snap", carrot="Nelson, Napoli, Danvers 126",
               radish="French Breakfast")

PALETTE = {
   "tomato": "#c0504d", "pepper": "#c9553d", "basil": "#6aa84f",
   "marigold": "#e8a33d", "cucumber": "#4a8db7", "squash": "#e0b13a",
   "mini": "#e08a3c", "vine": "#d98a5f", "melon": "#c25b5b",
   "cantaloupe": "#d9a15f", "corn": "#c9a227", "brassica": "#5c8a6a",
   "kale": "#3d6b52", "spinach": "#4f8f5c", "greens": "#8fbf70",
   "pea": "#7cb342", "garlic": "#b9a06a", "onion": "#a8577a",
   "root": "#d1743c", "sweetpotato": "#9c6b4f", "cover": "#9aab7a",
}

# ======================================================================
# 5. LAYOUTS, as (lateral, emitter) pairs
#     Bed M now has five laterals, so the nightshade year is symmetric:
#     tomatoes on the outer pair 44 in apart, peppers on the inner pair,
#     herbs down the centre line. The brassica year gains a third
#     succession row.
# ======================================================================

HINTS = {
   ("nightshade", "Lhalf"): dict(
       tom=[(1, 1), (1, 3), (1, 5), (4, 2), (4, 4), (4, 6)],
       pep=[(2, 1), (2, 3), (2, 5)], herb=[3]),
   ("nightshade", "S"): dict(
       tom=[(1, 1), (1, 3), (1, 5), (4, 2), (4, 4), (4, 6), (1, 6)],
       pep=[(2, 1), (2, 3), (2, 5), (2, 6)], herb=[3]),
   ("nightshade", "M"): dict(
       tom=[(1, 1), (1, 3), (1, 5), (1, 7), (1, 9),
            (5, 2), (5, 4), (5, 6), (5, 8)],
       pep=[(2, 2), (2, 4), (2, 6), (2, 8),
            (4, 2), (4, 4), (4, 6), (4, 8)], herb=[3]),

   ("cucurbit", "Lhalf"): dict(
       cuc=[(1, 1), (1, 3), (1, 5)], mini=[(1, 2), (1, 4)],
       sq=[(2, 1), (2, 6)]),
   ("cucurbit", "S"): dict(
       cuc=[(1, 1), (1, 3), (1, 5), (1, 6)], mini=[(1, 2), (1, 4)],
       sq=[(3, 2), (3, 6)]),
   ("cucurbit", "M"): dict(
       cuc=[(1, 1), (1, 3), (1, 5), (1, 7), (1, 9)], mini=[(1, 2), (1, 6)],
       sq=[(3, 2), (3, 6), (3, 9), (5, 4), (5, 8)]),

   ("brassica", "Lhalf"): dict(
       big=[(1, 1), (1, 3), (1, 5), (4, 1), (4, 3), (4, 5)],
       spin=[2], grn=[3]),
   ("brassica", "S"): dict(
       big=[(1, 1), (1, 3), (1, 5), (4, 2), (4, 4), (4, 6), (1, 6), (4, 1)],
       spin=[2], grn=[3]),
   ("brassica", "M"): dict(
       big=[(1, 1), (1, 3), (1, 5), (1, 7), (1, 9),
            (5, 1), (5, 3), (5, 5), (5, 7), (5, 9)],
       spin=[2], grn=[3, 4]),
}

# Band crops: rows, in-row spacing, fraction of length used.
BAND_DENSITY = dict(garlic=(2, 6, 1.0), onion=(2, 5, 1.0), pea=(1, 3, 1.0),
                   bean=(1, 6, 1.0), carrot=(1, 1.0, 0.8), radish=(1, 4, 1.0))


def band_count(crop, length):
   rows, spacing, frac = BAND_DENSITY[crop]
   return int(rows * length * frac / spacing)


def all_rows(key):
   """Bed rows are the drip lines, numbered from 1 at the north edge."""
   return tuple(range(1, garden_log.ROW_COUNT[key] + 1))


ALLIUM_ROWS = {"snap pea": (1,), "bush bean": (1,), "garlic": (2,),
              "onion": (3,), "carrot": (4, 5), "radish": (4, 5),
              "sweet potato": (2, 3)}


def plan_rows(crop, family, key):
   """The rows the plan gives a crop, read from the layouts so the maps and
   the log always agree. Broadcast covers take every row."""
   every = all_rows(key)
   if CROP[crop]["family"] == "cover":
       return every
   if family == "annex":
       if crop == "sweet corn":
           ys = [CORN["y0"] + i * CORN["step"] for i in range(CORN["rows"])]
       else:
           k = {"watermelon": "melon", "carving pumpkin": "vine"}.get(crop, crop)
           ys = [h["y"] for h in ANNEX_HILLS if h["key"] == k]
       lat = ANNEX["laterals"]
       return tuple(sorted({min(every, key=lambda r: abs(lat[r - 1] - y))
                            for y in ys})) or every
   if family == "allium":
       return tuple(r for r in ALLIUM_ROWS[crop] if r in every)
   cells = HINTS[(family, PLOTS[key]["geom"])][CROP[crop]["slot"]]
   return tuple(sorted({c[0] if isinstance(c, tuple) else c for c in cells}))


def rows_text(rows):
   return ("row " if len(rows) == 1 else "rows ") + ", ".join(map(str, rows))


def allium_bands(key, year=None):
   """Bed M gets five bands, so it carries two staggered root bands. The
   other plots get four. Every band is a spring finisher, which is
   exactly why the whole zone can dry down together in mid May. Given a
   year, your logged counts and varieties replace the plan's, and a band
   whose crop the log says never went in is marked so."""
   p = PLOTS[key]
   L, lat = p["length"], p["laterals"]
   b = [dict(lat=1, key="pea", title="SNAP PEAS, trellised",
             n=band_count("pea", L), crop="pea", slot="pea",
             after="out Mar 20, then bush beans"),
        dict(lat=2, key="garlic", title="GARLIC, double row",
             n=band_count("garlic", L), crop="garlic", slot="garlic",
             after="WATER OFF May 10"),
        dict(lat=3, key="onion", title="ONIONS, double row",
             n=band_count("onion", L), crop="onion", slot="onion",
             after="WATER OFF May 10"),
        dict(lat=4, key="root", title="CARROTS + radish",
             n=band_count("carrot", L), crop="carrot", slot="root",
             after="last pull by May")]
   if len(lat) == 5:
       b[3]["n"] = band_count("carrot", L) // 2
       b[3]["title"] = "CARROTS, early successions"
       b.append(dict(lat=5, key="root", title="CARROTS, late successions",
                     n=band_count("carrot", L) // 2, crop="carrot",
                     slot="root", after="last pull by May"))
   for band in b:
       band["seed"] = ROW_SEED[band["crop"]]
   if year is None:
       return b
   got, live = logged_slots(year, key)
   for slot in {band["slot"] for band in b}:
       mine = [band for band in b if band["slot"] == slot]
       logged = [q for q in LOG_PLANTINGS if q["plot"] == key and
                 q["year"] == year and not q["rows"] and
                 CROP[q["crop"]]["slot"] == slot]
       if logged:
           total = sum(q["count"] or 0 for q in logged)
           names = sorted({q["variety"] or q["crop"] for q in logged})
           for i, band in enumerate(mine):
               if total:
                   band["n"] = total // len(mine) + \
                       (1 if i < total % len(mine) else 0)
               band["seed"] = ", ".join(names)
       else:
           for band in mine:
               if band["lat"] not in live.get(slot, ()):
                   band["n"] = 0
                   band["after"] = "not planted (log)"
   return b


def _fill(year, key, slot, cells, defaults):
   """(cell, label, radius) for one kind of slot. Logged plantings take
   the planned positions in order, so the map shows your counts and
   varieties; a planned crop the log says never happened leaves its
   slots empty."""
   if year is None:
       return [(c, *defaults[i % len(defaults)]) for i, c in enumerate(cells)]
   got, live = logged_slots(year, key)
   if slot in got:
       return [(cells[i], lab, defaults[i % len(defaults)][1])
               for i, lab in enumerate(got[slot][:len(cells)])]
   return [(c, *defaults[i % len(defaults)]) for i, c in enumerate(cells)
           if c[0] in live.get(slot, ())]


def _live_rows(year, key, slot, rows):
   """Which of a slot's planned rows are still planted."""
   if year is None:
       return list(rows)
   got, live = logged_slots(year, key)
   return [r for r in rows if slot in got or r in live.get(slot, ())]


# How a crop logged in a particular row is drawn: mature radius in inches
# and palette colour. Anything not listed is a 5 in plant in its family's
# colour.
ROW_DRAW = {"tomato": (18, "tomato"), "tomatillo": (18, "tomato"),
           "pepper": (11, "pepper"), "eggplant": (11, "pepper"),
           "okra": (11, "pepper"), "basil": (7, "basil"),
           "marigold": (5, "marigold"), "cucumber": (9, "cucumber"),
           "summer squash": (20, "squash"), "winter squash": (24, "squash"),
           "mini pumpkin": (10, "mini"), "carving pumpkin": (42, "vine"),
           "watermelon": (36, "melon"), "cantaloupe": (24, "cantaloupe"),
           "kale": (12, "kale"), "collards": (12, "kale"),
           "broccoli": (11, "brassica"), "broccolini": (10, "brassica"),
           "cauliflower": (11, "brassica"), "cabbage": (11, "brassica"),
           "kohlrabi": (6, "brassica"), "spinach": (5, "spinach"),
           "garlic": (3, "garlic"), "onion": (3, "onion"),
           "leek": (3, "onion"), "shallot": (3, "onion"),
           "snap pea": (3, "pea"), "fava bean": (6, "pea"),
           "bush bean": (4, "pea"), "pole bean": (4, "pea"),
           "carrot": (3, "root"), "radish": (3, "root"), "beet": (3, "root"),
           "sweet potato": (16, "sweetpotato"), "sweet corn": (6, "corn")}
FAMILY_KEY = {"cover": "cover", "brassica": "greens", "allium": "root"}


def row_plantings(year, key):
   return [q for q in LOG_PLANTINGS
           if q["plot"] == key and q["year"] == year and q["rows"]]


def row_plants(year, key, keep=lambda q: True):
   """Map marks for crops logged in particular rows: your count spread
   evenly along each row, or a full row at mature spacing if you gave no
   count. Crops sharing a row are interleaved."""
   p, out = PLOTS[key], []
   mine = [q for q in row_plantings(year, key) if keep(q)]
   for q in mine:
       r, colour = ROW_DRAW.get(q["crop"], (
           5, FAMILY_KEY.get(CROP[q["crop"]]["family"], "greens")))
       for i, row in enumerate(q["rows"]):
           sharing = [o for o in mine if row in o["rows"]]
           at = next(n for n, o in enumerate(sharing) if o is q)
           if q["count"]:
               n, extra = divmod(q["count"], len(q["rows"]))
               n += i < extra
           else:
               n = max(1, int(p["length"] // (2 * r)))
           shown = min(n, 60)
           for j in range(shown):
               out.append(dict(
                   x=(j + (at + .5) / len(sharing)) * p["length"] / shown,
                   y=p["laterals"][row - 1], r=r, key=colour,
                   label=(q["variety"] or q["crop"]) if j == 0 else ""))
   return out


def layout(key, family, season="winter", year=None):
   """Returns (plants, bands). Plants carry x, y, radius, colour key and
   label; bands are drawn as stripes because true row spacing merges
   into a solid smear. Given a year, logged plantings replace the plan's
   counts and varieties."""
   p = PLOTS[key]
   g = GRIDS[key]
   lat, em = g["laterals"], g["emitters"]

   def xy(l, e):
       # Clamps or wraps 1-based lateral and emitter indices to available bounds
       safe_l = max(0, min(l - 1, len(lat) - 1))
       safe_e = max(0, min(e - 1, len(em) - 1))
       return em[safe_e], lat[safe_l]

   def put(slot, cells, defaults, colour_key):
       for cell, name, r in _fill(year, key, slot, cells, defaults):
           x, y = xy(*cell)
           k = colour_key(name) if callable(colour_key) else colour_key
           plants.append(dict(x=x, y=y, r=r, key=k, label=name))

   plants, bands = [], []
   if family == "allium":
       def in_season(q):
           return (6 <= q["start"].month <= 8) == (season == "summer")
       mine = row_plants(year, key, in_season) if year else []
       taken = {r for q in row_plantings(year, key) if in_season(q)
                for r in q["rows"]} if year else set()
       if season == "summer":
           for l in _live_rows(year, key, "slips", (2, 3)):
               x = 6.0
               while x <= p["length"] - 6:
                   plants.append(dict(x=x, y=lat[l - 1], r=16,
                                      key="sweetpotato", label=""))
                   x += 18
           return plants + mine, []
       for b in allium_bands(key, year):
           if b["lat"] in taken and not b["n"]:
               continue                  # drawn as your own plants
           bands.append(dict(y=lat[b["lat"] - 1], half=4.0, key=b["key"],
                             title=f'L{b["lat"]} . {b["title"]}',
                             detail=f'{b["seed"]}, {b["n"]} '
                                    f'{"cloves" if b["crop"] == "garlic" else "plants"}',
                             after=b["after"]))
       return mine, bands

   h = HINTS[(family, p["geom"])]
   if family == "nightshade":
       put("tom", h["tom"], TOMATOES, "tomato")
       put("pep", h["pep"], PEPPERS, "pepper")
       for l in _live_rows(year, key, "herb", h["herb"]):
           for k, x in enumerate(em):
               basil = k % 2 == 0
               plants.append(dict(x=x, y=lat[l - 1], r=7 if basil else 5,
                                  key="basil" if basil else "marigold",
                                  label=("basil" if k == 0 else
                                         "marigold" if k == 1 else "")))
   elif family == "cucurbit":
       put("cuc", h["cuc"], CUCUMBERS, "cucumber")
       put("mini", h["mini"], MINIS, "mini")
       put("sq", h["sq"], SQUASH, "squash")
   elif family == "brassica":
       put("big", h["big"], BRASSICAS,
           lambda n: "kale" if ("kale" in n.lower() or "collard" in n.lower())
           else "brassica")
       for l in _live_rows(year, key, "spin", h["spin"]):
           for k, x in enumerate(em):
               plants.append(dict(x=x, y=lat[l - 1], r=5, key="spinach",
                                  label=SPINACH[k] if k < 2 else ""))
       grn = _live_rows(year, key, "grn", h["grn"])
       for l in grn:
           for k, x in enumerate(em):
               plants.append(dict(x=x, y=lat[l - 1], r=5, key="greens",
                                  label=GREENS[k] if k < 2 and
                                  l == grn[0] else ""))
   if year:
       plants += row_plants(year, key)
   return plants, bands


def counts(key, family, year=None):
   """Plant tallies for the task list and the side panel, from the log
   where you have logged that plot. Crops logged in particular rows are
   already in the ground, so these count only what the plan still has."""
   p = PLOTS[key]
   if family == "allium":
       out = {}                          # M splits its carrots over two bands
       for b in allium_bands(key, year):
           out[b["crop"]] = out.get(b["crop"], 0) + b["n"]
       return out
   h = HINTS[(family, p["geom"])]
   n_em = len(GRIDS[key]["emitters"])

   def n(slot, cells):
       return len(_fill(year, key, slot, cells, [("", 0)]))

   def row(slot, laterals):
       return len(_live_rows(year, key, slot, laterals)) * n_em

   if family == "nightshade":
       herb = len(_live_rows(year, key, "herb", h["herb"]))
       return dict(tomato=n("tom", h["tom"]), pepper=n("pep", h["pep"]),
                   basil=math.ceil(n_em / 2) * herb,
                   marigold=(n_em // 2) * herb)
   if family == "cucurbit":
       return dict(cucumber=n("cuc", h["cuc"]), mini=n("mini", h["mini"]),
                   squash=n("sq", h["sq"]))
   return dict(large=n("big", h["big"]), spinach=row("spin", h["spin"]),
               greens=row("grn", h["grn"]))


def brassica_mix(n):
   if n < 6:
       return "kale, broccoli or cauliflower"
   kale = math.ceil(n / 2)
   broc = 2 if n < 9 else 3
   extra = n - kale - broc - 1
   parts = [f"{kale} kale", f"{broc} broccoli", "1 cauliflower"]
   if extra > 0:
       parts.append(f"{extra} broccolini or collards")
   return ", ".join(parts)


# ======================================================================
# 6. THE ANNEX, identical every year
# ======================================================================

ANNEX_HILLS = [
   dict(x=30, y=66, r=42, key="vine", label="Jack O'Lantern",
        dx=-1, dy=1, note="west + north, out of the annex"),
   dict(x=90, y=66, r=42, key="vine", label="Small Sugar",
        dx=0, dy=1, note="north"),
   dict(x=150, y=66, r=36, key="melon", label="Sugar Baby",
        dx=0, dy=1, note="north"),
   dict(x=30, y=30, r=36, key="melon", label="Blacktail Mtn",
        dx=-1, dy=0, note="west"),
   dict(x=90, y=30, r=24, key="cantaloupe", label="Ambrosia",
        dx=0, dy=-1, note="30 in clears the trellis shadow"),
   dict(x=150, y=30, r=24, key="cantaloupe", label="Sugar Cube",
        dx=0, dy=-1, note="south strip"),
]
CORN = dict(x0=186, y0=42, cols=5, rows=5, step=12, variety="Bodacious")

# ======================================================================
# 7. TASK CALENDAR
#     Dates are data; every quantity is computed from the layouts above,
#     so the five-lateral Bed M changes the numbers without my retyping
#     them. Harvest is deliberately absent.
# ======================================================================

ORDER = ["Sep", "Sep 5 to 12", "Sep 10", "Sep 15 on", "Oct 1 on",
        "Oct 15 on", "Oct 15 to 25", "Oct 25", "Nov, week 1", "Nov 5 to 15",
        "Nov 10 to 20", "Dec", "Jan 15", "Jan 20", "mid Jan", "Feb",
        "mid Feb", "Mar 1", "Mar 15", "Mar 20", "Apr 10", "mid Apr",
        "May 1", "May 10", "late May", "Jun 1", "Jun 1 to 10", "mid Jun",
        "early Jul", "Jul 1 to 10", "each season"]


def trays(n):
   return math.ceil(n / TRAY_YIELD)


def tasks(year):
   R = []

   # `left` is how much of the planned crop the log still leaves to do: a
   # task whose rows are all taken by your own plantings drops out.
   def add(when, action, units, kind="", left=1):
       if left:
           R.append(dict(when=when, action=action, units=units, kind=kind))

   # Normally one plot per family. A log can leave a family with no
   # plot (its tasks drop out) or with two (each gets its own).
   def plots_of(fam):
       return [k for k in PLOT_ORDER if program_family(year, k) == fam]

   def left(k, *crops, flush=0):
       """Share of these crops' planned rows still on the plan, from 0 to 1.
       Always 1 in a plot with nothing logged by row."""
       if not any(r["rows"] and r["plot"] == k and rot_year(r["date"]) == year
                  for r in LOG_ROWS if r["action"] in ("plant", "skip")):
           return 1
       now = {(p["crop"], p["start"]): p["rows"] for p in timeline(k)
              if p["source"] == "plan" and p["year"] == year}
       share = []
       for c in crops:
           p = [q for q in plan_plantings(year, k) if q["crop"] == c][flush]
           share.append(len(now.get((c, p["start"]), ())) / len(p["rows"]))
       return max(share)

   # brassicas
   for n_b, b in enumerate(plots_of("brassica")):
       cb = counts(b, "brassica", year)
       add("Sep 5 to 12", f"start brassicas in trays for {b}",
           f'{cb["large"]} plants: {brassica_mix(cb["large"])}. '
           f'Sow {trays(cb["large"])} cells', "tray",
           left(b, "kale", "broccoli", "cauliflower"))
       add("Oct 1 on", f"direct sow lettuce and Asian greens in {b}",
           f'{cb["greens"]} positions, resown every 3 weeks to mid Feb', "direct",
           left(b, "lettuce", "asian greens"))
       add("Oct 15 on", f"direct sow spinach in {b}",
           f'{cb["spinach"]} positions, ~20 seeds each, every 2 to 3 weeks',
           "direct", left(b, "spinach"))
       add("Oct 15 to 25", f"transplant brassicas into {b}",
           f'{cb["large"]} plants on the outer laterals, row cover on', "plant",
           left(b, "kale", "broccoli", "cauliflower"))
       add("mid Jan", "last spinach sowing of the season",
           "later sowings bolt before they are worth eating", "direct",
           left(b, "spinach"))
       part = left(b, "buckwheat")
       add("late May", f"clear {b}, broadcast buckwheat",
           f'{area_sqft(PLOTS[b]) * part:.0f} sq ft, about '
           f'{area_sqft(PLOTS[b]) * part * 0.04:.1f} oz', "direct", part)
       part = left(b, "cowpea")
       add("early Jul", f"chop buckwheat, sow cowpeas in {b}",
           f'{area_sqft(PLOTS[b]) * part:.0f} sq ft, about '
           f'{area_sqft(PLOTS[b]) * part * 0.08:.1f} oz', "direct", part)

   # alliums and roots
   for n_a, a in enumerate(plots_of("allium")):
       ca = counts(a, "allium", year)
       lb = 1.0 if ca["garlic"] > 30 else 0.5
       add("Sep", "order softneck garlic before it sells out",
           f'{ca["garlic"]} cloves from ~{math.ceil(ca["garlic"] / 5)} bulbs, '
           f'so order {lb:g} lb', "buy", left(a, "garlic"))
       add("Sep 10", f"start onions in trays for {a}",
           f'{ca["onion"]} plants. Sow {trays(ca["onion"])} cells', "tray",
           left(a, "onion"))
       add("Sep 15 on", f"direct sow carrots in {a}",
           f'{ca["carrot"]} carrots total, in 6 sowings of '
           f'~{max(1, round(ca["carrot"] / 6))} seeds', "direct",
           left(a, "carrot"))
       add("Sep 15 on", "direct sow radish between the carrot sowings",
           f'{band_count("radish", PLOTS[a]["length"])} positions per round, '
           f'4 in apart, marking the rows', "direct", left(a, "radish"))
       add("Oct 25", f"plant garlic in {a}, double row 3 in either side",
           f'{ca["garlic"]} cloves, 6 in apart', "plant", left(a, "garlic"))
       add("Oct 25", f"direct sow snap peas in {a} at the trellis",
           f'{ca["pea"]} seeds, 3 in apart', "direct", left(a, "snap pea"))
       add("Nov 10 to 20", f"transplant onions into {a}",
           f'{ca["onion"]} plants, 5 in apart in a double row', "plant",
           left(a, "onion"))
       add("Mar 20", f"pull spent peas, direct sow bush beans in {a}",
           f'{band_count("bean", PLOTS[a]["length"])} seeds, 6 in apart',
           "direct", left(a, "bush bean"))
       add("Jun 1 to 10", f"plant sweet potato slips in {a}",
           f"{round(8 * left(a, 'sweet potato'))} slips at 18 in, into the "
           f"vacated garlic and onion bands", "plant",
           left(a, "sweet potato"))

   # nightshades
   for nn_, n_ in enumerate(plots_of("nightshade")):
       cn = counts(n_, "nightshade", year)
       add("Dec", "place the spring seed order",
           "before the January catalogue rush thins the selection", "buy")
       add("Jan 15", f"start peppers on the heat mat for {n_}",
           f'{cn["pepper"]} plants at 80 to 85 F. Sow '
           f'{trays(cn["pepper"]) + 2} cells, they germinate slowly', "tray",
           left(n_, "pepper"))
       add("Jan 20", f"start tomatoes on the heat mat for {n_}",
           f'{cn["tomato"]} plants at 75 to 85 F. Sow {trays(cn["tomato"])} '
           f'cells', "tray", left(n_, "tomato"))
       add("Mar 1", "start basil and marigold in trays",
           f'{cn["basil"]} basil, {cn["marigold"]} marigold. Sow '
           f'{trays(cn["basil"])} and {trays(cn["marigold"])} cells', "tray",
           left(n_, "basil"))
       add("Mar 15", f"transplant tomatoes into {n_}, set the trellis",
           f'{cn["tomato"]} plants, staggered across the outer laterals',
           "plant", left(n_, "tomato"))
       add("Apr 10", f"transplant peppers, basil, marigold into {n_}",
           f'{cn["pepper"]} peppers, {cn["basil"]} basil, '
           f'{cn["marigold"]} marigold', "plant",
           left(n_, "pepper", "basil"))

   # cucurbits
   for n_c, c in enumerate(plots_of("cucurbit")):
       cc = counts(c, "cucurbit", year)
       add("May 1", f"direct sow cucumbers in {c} at the trellis",
           f'{cc["cucumber"]} positions, 2 seeds each, thin to 1', "direct",
           left(c, "cucumber"))
       add("May 1", f"direct sow summer squash in {c}",
           f'{cc["squash"]} positions, 2 seeds each, thin to 1', "direct",
           left(c, "summer squash"))
       add("mid Jun", "direct sow the second cucumber flush",
           f'{cc["cucumber"]} seeds into the trellis gaps', "direct",
           left(c, "cucumber", flush=1))
       add("Jul 1 to 10", f"direct sow mini pumpkins in {c}",
           f'{cc["mini"] * 2} seeds at {cc["mini"]} trellis positions, thin '
           f'to 1 each', "direct", left(c, "mini pumpkin"))

   # cover crop on the two resting plots, unless the log says it was
   # skipped (or replaced) there this year
   def has_cover(k):
       return any(p["crop"] == "winter cover" and p["year"] == year
                  for p in timeline(k))
   rest = [k for k in plots_of("nightshade") + plots_of("cucurbit")
           if has_cover(k)]
   ra = sum(area_sqft(PLOTS[k]) * left(k, "winter cover") for k in rest)
   if rest:
       add("Nov 5 to 15",
           f'broadcast winter cover crop into {" and ".join(rest)}',
           f'{ra:.0f} sq ft, about {ra * 0.17:.0f} oz of bell bean, vetch '
           f'and oat mix', "direct")
       add("mid Feb", "chop the winter cover crop in at flowering",
           f'{ra:.0f} sq ft, at flowering and not before', "cultivate")

   # annex, the same every year
   annex_cover = has_cover("annex")
   add("Nov, week 1", "clear ALL annex vine debris" +
       (", then sow cover crop" if annex_cover else ""),
       ("160 sq ft, ~1.5 lb cowpeas. " if annex_cover else "") +
       "Squash bugs overwinter in the debris",
       "cultivate")
   add("Feb", "order melon and pumpkin seed, corn, and sweet potato slips",
       "slips sell out by February", "buy")
   add("Apr 10", "start annex melons in cells",
       "2 watermelon and 2 cantaloupe. Sow 8 cells, 2 per hill", "tray")
   add("mid Apr", "direct sow the annex corn block",
       "30 seeds for 25 plants, 5 x 5 on a 12 in grid, never a row",
       "direct")
   add("May 1", "transplant annex melon hills",
       "4 hills, one plant each, a barrow of compost worked into each",
       "plant")
   add("Jul 1 to 10", "direct sow annex carving pumpkins",
       "2 hills, 3 seeds each, thin to 1. 95 to 110 days lands mid Oct",
       "direct")
   add("each season", "move every annex hill within the plot",
       "rotation hygiene, since the annex sits outside the four year cycle",
       "cultivate")

   # the one date that punishes forgetting
   for a in plots_of("allium"):
       if PLOTS[a]["station"] == 1:
           add("May 10", f"SHUT THE BALL VALVE on {a}",
               "alliums go bone dry for a fortnight or the bulbs will not "
               "cure and will rot in storage", "valve")
           add("Jun 1", f"reopen {a} for the sweet potato slips",
               "after the garlic and onions are lifted and curing", "valve")
       else:
           add("May 10", f"stop watering {a} at the controller",
               f'{a} has its own solenoid, so no valve to turn', "valve")

   R.sort(key=lambda r: ORDER.index(r["when"]) if r["when"] in ORDER else 99)
   return R


SUCCESSIONS = [("carrots + radish", "Sep 15 to late Feb", "3 weeks"),
              ("lettuce, arugula, Asian greens, cilantro",
               "Oct 1 to mid Feb", "3 weeks"),
              ("spinach", "Oct 15 to mid Jan only", "2 to 3 weeks"),
              ("cucumbers", "May 1 and mid Jun", "two flushes")]
PULSES = [("carrots", "two 5 min pulses daily", "10 to 14 days"),
         ("brassica transplants", "one 5 min pulse daily", "10 days"),
         ("sweet potato slips", "one 5 min pulse daily", "the first week")]


# ======================================================================
# 8. WHAT ACTUALLY HAPPENED
#     garden_log.csv records what you really planted, pulled and changed.
#     Here it is blended with the plan:
#       - a plot you never mention follows the plan;
#       - in a plot you do log, your plantings replace the planned ones,
#         planned crops dated after your latest entry are still expected,
#         and planned crops dated before it that you did not log are taken
#         as never planted;
#       - a skip row drops a planned crop you never planted that season,
#         without touching anything else in the plot;
#       - a planting logged in particular rows replaces the plan in those
#         rows only, and the plot's other rows carry on as planned;
#       - a crop you log runs as long as the plan would have run it, from
#         YOUR date, unless you log when it came out;
#       - whatever family you mostly grew in a plot becomes that plot's
#         family for the year, and if that breaks the plan, the later
#         years are re-planned around what really happened.
# ======================================================================

LOG_ROWS, _LOG_PROBLEMS = garden_log.load()
ROTATION_PLAN = {y: dict(r) for y, r in ROTATION.items()}
NOTES = []        # (year or None, kind, text) for the plan-vs-actual sheet


def _note(year, kind, text):
   NOTES.append((year, kind, text))


for _p in _LOG_PROBLEMS:
   _note(None, "problem", _p)


def _planned_span(crop):
   """How long the plan keeps this crop in the ground, in days."""
   for prog in PROGRAM.values():
       for name, a, b in prog:
           if name == crop:
               return (ydate(1, *b) - ydate(1, *a)).days
   return sum(CROP[crop]["days"])


def _log_plantings():
   out = []
   for r in LOG_ROWS:
       if r["action"] not in ("plant", "pull", "skip"):
           continue
       name = crop_name(r["crop"]) if r["crop"] else None
       if r["crop"] and name is None:
           _note(None, "problem", f'line {r["line"]}: crop "{r["crop"]}" '
                 f'is not in the catalogue (python garden_data.py --crops), '
                 f'row skipped')
           continue
       r["crop"] = name
       if r["action"] != "plant":
           continue
       y = rot_year(r["date"])
       if not 1 <= y <= 4:
           _note(None, "problem", f'line {r["line"]}: {r["date"]} is '
                 f'outside the four rotation years, row skipped')
           continue
       out.append(dict(crop=name, plot=r["plot"], year=y, start=r["date"],
                       end=r["date"] + dt.timedelta(days=_planned_span(name)),
                       count=r["count"], variety=r["variety"], source="log",
                       rows=r["rows"],
                       line=r["line"]))
   return out


LOG_PLANTINGS = _log_plantings()


def _logged_family(year, key):
   """The rotation family you mostly grew in a plot that year, or None if
   you logged none. Each row goes to the family with the most days in the
   ground there (a planting logged without a row counts in every row), a
   row you logged nothing in stays with the plan, and the plot takes the
   family holding the most rows. A tie keeps the plan's family."""
   days = {r: {} for r in all_rows(key)}
   for p in LOG_PLANTINGS:
       f = CROP[p["crop"]]["family"]
       if p["plot"] == key and p["year"] == year and f in ROT_FAMILIES:
           for r in p["rows"] or all_rows(key):
               days[r][f] = days[r].get(f, 0) + (p["end"] - p["start"]).days
   if not any(days.values()):
       return None
   plan = ROTATION_PLAN[year][key]
   held, total = {}, {}
   for d in days.values():
       f = max(d, key=d.get) if d else plan
       held[f] = held.get(f, 0) + 1
       for g, n in d.items():
           total[g] = total.get(g, 0) + n
   return max(held, key=lambda f: (held[f], f == plan, total.get(f, 0)))


def _best_year(rot, year):
   """Assign the four families to the four plots for `year`, keeping each
   family as long away from its last visit to each plot as possible. Ties
   go to the original plan."""
   best, best_score = None, None
   for perm in permutations(ROT_FAMILIES):
       pick = dict(zip(PLOT_ORDER, perm))
       gaps = []
       for k, f in pick.items():
           seen = [yy for yy in range(1, year) if rot[yy][k] == f]
           gaps.append(year - max(seen) if seen else 9)
       same = sum(pick[k] == ROTATION_PLAN[year][k] for k in PLOT_ORDER)
       score = (min(gaps), sum(gaps), same)
       if best_score is None or score > best_score:
           best, best_score = pick, score
   return best


def _effective_rotation():
   rot = {y: dict(ROTATION_PLAN[y]) for y in ROTATION_PLAN}
   # the annex is outside the rotation, so only the beds are asked
   logged = {(y, k): _logged_family(y, k) for y in rot for k in PLOT_ORDER}
   logged = {yk: f for yk, f in logged.items() if f}
   last = max((y for y, _ in logged), default=0)
   for (y, k), f in logged.items():
       rot[y][k] = f
   for y in range(1, last + 1):
       fams = [rot[y][k] for k in PLOT_ORDER]
       for f in ROT_FAMILIES:
           n = fams.count(f)
           if n == 0:
               _note(y, "rotation", f"no plot grows {FAMILY_LABEL[f].lower()}"
                     f" this year")
           elif n > 1:
               where = ", ".join(k for k in PLOT_ORDER if rot[y][k] == f)
               _note(y, "rotation", f"{FAMILY_LABEL[f].lower()} in {n} plots "
                     f"({where})")
   deviated = any(rot[y][k] != ROTATION_PLAN[y][k]
                  for y in range(1, last + 1) for k in PLOT_ORDER)
   if deviated:
       for y in range(last + 1, 5):
           rot[y] = _best_year(rot, y)
           moved = [k for k in PLOT_ORDER if rot[y][k] != ROTATION_PLAN[y][k]]
           if moved:
               _note(y, "re-planned", "rotation re-planned around what you "
                     "grew: " + ", ".join(
                         f"{k} {ROTATION_PLAN[y][k]} -> {rot[y][k]}"
                         for k in moved))
   return rot


ROTATION = _effective_rotation()


def program_family(year, key):
   """The family whose program a plot's unlogged rows follow. That is the
   plot's rotation family, except where you logged only by row: there the
   other rows stay on the original plan, even if what you put in the rest
   makes the plot count as another family for the rotation."""
   mine = [p for p in LOG_PLANTINGS if p["plot"] == key and p["year"] == year]
   if mine and all(p["rows"] for p in mine):
       return ROTATION_PLAN[year][key]
   return ROTATION[year][key]


def plan_plantings(year, key):
   fam = "annex" if key == "annex" else program_family(year, key)
   out = []
   for crop, a, b in PROGRAM[fam]:
       out.append(dict(crop=crop, plot=key, year=year,
                       start=ydate(year, *a), end=ydate(year, *b),
                       count=None, variety="", source="plan", line=None,
                       rows=plan_rows(crop, fam, key)))
   return out


def _out_by(q, row):
   """When a logged planting leaves a given row: its own end, or sooner if
   you logged a pull that covers it."""
   return min([q["end"]] + [
       r["date"] for r in LOG_ROWS
       if r["action"] == "pull" and r["plot"] == q["plot"]
       and r["crop"] in (None, q["crop"]) and q["start"] < r["date"]
       and (r["rows"] is None or row in r["rows"])])


def _gives_way(p, row, logged):
   """Does planned crop `p` give up this row to what you logged in it? Yes
   if it would have been less than half done when yours went in; if yours is
   still young when it is due (under a quarter of its time in the ground);
   or, for a broadcast cover, if yours is still growing there. A planned
   crop that was finishing anyway is taken to have happened."""
   cover = CROP[p["crop"]]["family"] == "cover"
   for q in logged:
       if not q["rows"] or row not in q["rows"]:
           continue
       if p["start"] <= q["start"]:
           if p["end"] - q["start"] > (p["end"] - p["start"]) / 2:
               return True
       elif p["start"] < _out_by(q, row) and (
               cover or (p["start"] - q["start"]).days <
               (q["end"] - q["start"]).days / 4):
           return True
   return False


@lru_cache(maxsize=None)
def timeline(key):
   """Every planting in a plot across the four years, plan and log
   blended, with your pulls applied."""
   out = []
   for y in range(1, 5):
       plan = plan_plantings(y, key)
       logged = [dict(p) for p in LOG_PLANTINGS
                 if p["plot"] == key and p["year"] == y]
       if not logged:
           out += plan
           continue
       whole = [p for p in logged if not p["rows"]]
       horizon = max((p["start"] for p in whole), default=dt.date.min)
       have = {p["crop"] for p in whole}
       for p in plan:
           if p["crop"] in have:
               continue
           if p["start"] > horizon:
               lost = [r for r in p["rows"] if _gives_way(p, r, logged)]
               if lost:
                   _note(y, "row taken", f'{key} {rows_text(lost)}: what you '
                         f'logged there replaces the planned {p["crop"]} '
                         f'({p["start"]:%b %d})')
                   p["rows"] = tuple(r for r in p["rows"] if r not in lost)
               if p["rows"]:
                   out.append(p)
           else:
               _note(y, "not logged", f'{key}: planned {p["crop"]} '
                     f'({p["start"]:%b %d}) is not in the log, so it is '
                     f'taken as not planted')
       for p in logged:
           f = CROP[p["crop"]]["family"]
           if key != "annex" and f in ROT_FAMILIES and \
                   f != program_family(y, key):
               at = f' {rows_text(p["rows"])}' if p["rows"] else ""
               _note(y, "mixed", f'{key}{at}: {p["crop"]} ({f}) planted in a '
                     f'{program_family(y, key)} year')
       out += logged
   for r in LOG_ROWS:
       if r["action"] != "skip" or r["plot"] != key or not r["crop"]:
           continue
       y = rot_year(r["date"])
       at = f' {rows_text(r["rows"])}' if r["rows"] else ""
       gone = [p for p in out if p["source"] == "plan"
               and p["crop"] == r["crop"] and rot_year(p["start"]) == y
               and set(p["rows"]) & set(r["rows"] or p["rows"])]
       if gone:
           for p in gone:
               p["rows"] = tuple(n for n in p["rows"]
                                 if r["rows"] and n not in r["rows"])
           out = [p for p in out if p["source"] == "log" or p["rows"]]
           _note(y, "skipped", f'{key}{at}: planned {r["crop"]} '
                 f'({gone[0]["start"]:%b %d}) was not planted')
       elif not (1 <= y <= 4 and any(
               p["crop"] == r["crop"] and
               set(p["rows"]) & set(r["rows"] or p["rows"])
               for p in plan_plantings(y, key))):
           _note(y, "problem", f'line {r["line"]}: skip of {r["crop"]} in '
                 f'{key}{at} matched nothing planned in year {y}')
   for r in LOG_ROWS:
       if r["action"] != "pull" or r["plot"] != key:
           continue
       at = f' {rows_text(r["rows"])}' if r["rows"] else ""
       hit = [p for p in out if p["start"] < r["date"] < p["end"]
              and (r["crop"] is None or p["crop"] == r["crop"])
              and (r["rows"] is None or
                   set(p["rows"] or all_rows(key)) & set(r["rows"]))]
       for p in hit:
           rows = p["rows"] or all_rows(key)
           stay = tuple(n for n in rows if r["rows"] and n not in r["rows"])
           if stay:                      # the other rows keep growing
               n = p["count"] and round(p["count"] * len(stay) / len(rows))
               out.append(dict(p, rows=stay, count=n))
               p["rows"] = tuple(n for n in rows if n not in stay)
               p["count"] = p["count"] and p["count"] - n
           p["end"] = r["date"]
       if not hit:
           _note(rot_year(r["date"]), "problem", f'line {r["line"]}: pull of '
                 f'{r["crop"] or "everything"} in {key}{at} on {r["date"]} '
                 f'matched nothing growing')
   return out


@lru_cache(maxsize=None)
def plot_days(key):
   """{date: (garden Kc, family)} for every day of the four years. The
   coefficient is the thirstiest irrigated crop's; the family is that of
   the crop with the most demand, rotation families first."""
   tl = [p for p in timeline(key) if CROP[p["crop"]]["irrigate"]]
   d, end = year_start(1), year_end(4)
   out = {}
   while d <= end:
       live = [(kc_at(p["crop"], (d - p["start"]).days), p["crop"])
               for p in tl if p["start"] <= d < p["end"]]
       if live:
           kc = max(k for k, _ in live)
           fams = sorted(((CROP[c]["family"] in ROT_FAMILIES, k,
                           CROP[c]["family"]) for k, c in live), reverse=True)
           out[d] = (kc, fams[0][2])
       else:
           out[d] = (0.0, None)
       d += dt.timedelta(days=1)
   return out


def month_index(d):
   return (d.month - 10) % 12


@lru_cache(maxsize=None)
def _plot_months(key, year):
   days = plot_days(key)
   out = []
   for i in range(12):
       d, last = month_start(year, i), month_end(year, i)
       vals = []
       while d <= last:
           vals.append(days[d])
           d += dt.timedelta(days=1)
       live = [v for v in vals if v[0] > KC_ON]
       if len(live) < GAP_DAYS:
           out.append(dict(on=False, kc=0.0, family=None, days=len(live)))
           continue
       fam_days = {}
       for _, f in live:
           fam_days[f] = fam_days.get(f, 0) + 1
       out.append(dict(on=True, kc=sum(k for k, _ in live) / len(live),
                       family=max(fam_days, key=fam_days.get),
                       days=len(live)))
   return tuple(out)


def plot_months(key, year):
   """Per month: on, mean garden Kc over growing days, main family."""
   return [dict(m) for m in _plot_months(key, year)]


def _active(key, d):
   return plot_days(key)[d][0] > KC_ON


def _debounced(key_list, year):
   """Daily on/off for a set of plots, with empty spells shorter than
   GAP_DAYS filled in so a one-day gap between crops is not an event."""
   d0, d1 = year_start(year), year_end(year)
   days = [d0 + dt.timedelta(days=n) for n in range((d1 - d0).days + 1)]
   state = {k: [_active(k, d) for d in days] for k in key_list}
   for k in key_list:
       s = state[k]
       n = 0
       while n < len(s):
           if s[n]:
               n += 1
               continue
           m = n
           while m < len(s) and not s[m]:
               m += 1
           if 0 < n and m < len(s) and m - n < GAP_DAYS:
               for q in range(n, m):
                   s[q] = True
           n = m
   return days, state


def zone_events(station, year):
   """(date, kind, text): the zone coming off or back onto its schedule,
   and on Bed L which ball valves to have open."""
   keys = station_plots(station)
   days, state = _debounced(keys, year)
   if year > 1:                        # carry on from the day before
       eve = year_start(year) - dt.timedelta(days=1)
       last_open = tuple(k for k in keys if _active(k, eve))
   else:                               # year one starts as planned
       last_open = tuple(k for k in keys if state[k][0])
   prev_on = bool(last_open)
   out = []
   d0 = days[0]
   if year == 1 and not prev_on:
       out.append((d0, "off", "leave the zone OFF every schedule for now"))
   if len(keys) > 1 and prev_on and (year == 1 or last_open !=
                                     tuple(k for k in keys if state[k][0])):
       first = tuple(k for k in keys if state[k][0]) or last_open
       shut = [k for k in keys if k not in first]
       out.append((d0, "valve", "open both ball valves" if not shut else
                   f"open {first[0]}, shut {shut[0]}"))
       last_open = first
   for n, d in enumerate(days):
       open_ = tuple(k for k in keys if state[k][n])
       on = bool(open_)
       if on != prev_on:
           out.append((d, "on" if on else "off",
                       "add the zone back to its Flex schedule" if on else
                       "remove the zone from its Flex schedule"))
       if len(keys) > 1 and on and open_ != last_open:
           shut = [k for k in keys if k not in open_]
           out.append((d, "valve", "open both ball valves" if not shut else
                       f"open {open_[0]}, shut {shut[0]}"))
       prev_on = on
       if on:
           last_open = open_
   return out


def valves(year):
   """Which half of Bed L is open each month: both, L1 or L2."""
   out = []
   for i in range(12):
       on = [k for k in ("L1", "L2") if plot_months(k, year)[i]["on"]]
       out.append(on[0] if len(on) == 1 else "both")
   return out


def valve_notes(year):
   """{month index: short note} for the valve row of the schedule sheet."""
   notes = {}
   for d, kind, text in zone_events(1, year):
       if kind == "valve":
           short = ("both open" if "both" in text
                    else "shut " + text.split("shut ")[1])
           k = month_index(d)
           if k not in notes or short.startswith("shut"):
               notes[k] = f"{short} {d:%b} {d.day}"
   return notes


def logged_slots(year, key):
   """Labels per map slot from the log, in planting order and expanded by
   count (plantings logged in particular rows are drawn by row_plants
   instead), and {slot: rows} for what the blended plan still fills."""
   got, live = {}, {}
   for p in LOG_PLANTINGS:
       slot = CROP[p["crop"]]["slot"]
       if p["plot"] == key and p["year"] == year and slot and not p["rows"]:
           label = p["variety"] or p["crop"]
           got.setdefault(slot, []).extend([label] * (p["count"] or 1))
   for p in timeline(key):
       slot = "slips" if p["crop"] == "sweet potato" \
           else CROP[p["crop"]]["slot"]
       if p["year"] == year and slot:
           live.setdefault(slot, set()).update(p["rows"] or all_rows(key))
   return got, live


def logged_counts(year, key):
   """Plant counts from the log by crop, for tallies and panels."""
   out = {}
   for p in LOG_PLANTINGS:
       if p["plot"] == key and p["year"] == year:
           out[p["crop"]] = out.get(p["crop"], 0) + (p["count"] or 0)
   return out


def actual_report():
   """Everything worth knowing about plan versus reality, for the sheet
   and the terminal: problems first, then by year."""
   for k in PLOT_ORDER + ["annex"]:
       timeline(k)                       # populates the notes
   for y in range(1, 5):
       for st in (1, 2, 3, 5):
           z = rachio_zone(st, y)
           own = sorted({s for mo in z["months"] for s in mo["own"]})
           if own:
               _note(y, "your settings", f'station {st}: you hold '
                     f'{", ".join(SETTING_LABEL[s] for s in own)}; the model '
                     f'will not suggest over it until you log value auto')
   seen, out = set(), []
   order = {"problem": 0, "rotation": 1, "re-planned": 2, "mixed": 3,
            "row taken": 4, "not logged": 5, "your settings": 6}
   def line_no(text):
       m = re.match(r"line (\d+)", text)
       return int(m.group(1)) if m else 0

   for n in sorted(NOTES, key=lambda n: (n[0] or 0, order.get(n[1], 9),
                                         line_no(n[2]))):
       if n not in seen:
           seen.add(n)
           out.append(n)
   return out


def report():
   L = [f"ALTADENA . zone 10b . "
        f"{sum(area_sqft(p) for p in PLOTS.values()) + 160:.0f} sq ft", ""]
   L.append(f'{"plot":6}{"size in":>13}{"sq ft":>7}{"lat":>5}{"sp":>7}'
            f'{"emit":>6}{"gph":>7}{"in/hr":>7}{"0.25in":>8}{"1in":>6}'
            f'{"stn":>5}')
   for k in PLOT_ORDER + ["annex"]:
       p = PLOTS.get(k) or ANNEX
       g = GRIDS[k]
       L.append(f'{k:6}{p["width"]:.0f} x {p["length"]:<7.0f}'
                f'{p["width"] * p["length"] / 144:7.1f}'
                f'{len(g["laterals"]):5}{g["lateral_spacing"]:7.2f}'
                f'{g["count"]:6}{g["gph"]:7.1f}{g["rate"]:7.2f}'
                f'{g["min_quarter"]:6} m{g["min_one"]:5}m'
                f'{p["station"]:5}')
   L += ["", "ROTATION"]
   for y in sorted(ROTATION):
       L.append(f'  year {y}  ' + "  ".join(
           f'{k}: {ROTATION[y][k]}' for k in PLOT_ORDER))
   return "\n".join(L)


def main():
   ap = argparse.ArgumentParser()
   ap.add_argument("--tasks", type=int, choices=[1, 2, 3, 4])
   ap.add_argument("--rachio", type=int, choices=[1, 2, 3, 4])
   ap.add_argument("--actual", action="store_true",
                   help="plan versus garden_log.csv")
   ap.add_argument("--crops", action="store_true",
                   help="crop names the log understands")
   args = ap.parse_args()
   if args.crops:
       for fam in ROT_FAMILIES + ("other", "companion", "cover"):
           names = [n for n, c in CROP.items() if c["family"] == fam]
           print(f'{fam:11} {", ".join(names)}')
       print(f'\nalso accepted: {", ".join(sorted(ALIASES))}')
   elif args.actual:
       print(f"{len(LOG_ROWS)} log rows, {len(LOG_PLANTINGS)} plantings\n")
       print("ROTATION, plan -> now")
       for y in sorted(ROTATION):
           print(f'  year {y}  ' + "  ".join(
               f'{k}: {ROTATION_PLAN[y][k]}' +
               ("" if ROTATION[y][k] == ROTATION_PLAN[y][k]
                else f' -> {ROTATION[y][k]}') for k in PLOT_ORDER))
       print()
       for y, kind, text in actual_report():
           print(f'  {"y" + str(y) if y else "  "} {kind:13} {text}')
   elif args.rachio:
       y = args.rachio
       for st in (1, 2, 3, 5):
           z = rachio_zone(st, y)
           print(f'\nstation {st} {z["label"]} . {z["rate"]} in/hr . '
                 f'{z["area"]} sq ft . {" + ".join(z["families"])}')
           for i, mo in enumerate(z["months"]):
               if not mo["on"]:
                   print(f'  {MONTHS[i]}  off')
                   continue
               d, mn = mo["run"]
               own = f'  YOURS: {", ".join(sorted(mo["own"]))}' \
                   if mo["own"] else ""
               print(f'  {MONTHS[i]}  Kc {mo["kc"]:.2f} (ideal '
                     f'{mo["ideal"]:.2f})  RD {mo["rd"]:g}  MAD {mo["mad"]:g}'
                     f'  -> {every_text(d)}, {mn} min{own}')
       print(f"\nEDITS, year {y}")
       for when, st, what, why in rachio_edits(y):
           print(f'  {when:%b %d}  stn {st}  {what}   ({why})')
   elif args.tasks:
       for r in tasks(args.tasks):
           print(f'{r["when"]:16} {r["action"]:52} {r["units"]}')
   else:
       print(report())
       probs = [n for n in actual_report() if n[1] == "problem"]
       if probs:
           print(f"\n{len(probs)} problem(s) in garden_log.csv: "
                 f"python garden_data.py --actual")


if __name__ == "__main__":
   main()