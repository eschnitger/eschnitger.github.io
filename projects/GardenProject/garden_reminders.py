"""
Put a rotation year's garden tasks and Rachio checklist into Apple Reminders.

    python3 garden_reminders.py 1 --dry-run   # list what would be added
    python3 garden_reminders.py 1             # add them to the "Garden" list
    python3 garden_reminders.py 1 --all       # include dates already past

Each reminder carries a tag line in its notes ("garden-id: ..."), so running
it again adds only what is new. Nothing is ever deleted: when a log entry
moves a task, the old reminder stays and the script lists it as no longer in
the plan, for you to tick off or delete in Reminders.

The first run asks macOS for permission to use Reminders. The same list of
reminders feeds the website's "Add to Reminders" button (see items()).
"""

import argparse
import datetime as dt
import hashlib
import json
import re
import subprocess
import sys

import garden_data as G

LIST = "Garden"
MONTHS = {m: i for i, m in enumerate(
   "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(), 1)}
PART = {"early": 1, "mid": 15, "late": 25}


def task_date(year, when):
   """Due date for a task's 'when' text ('Sep 5 to 12', 'mid Jan',
   'Nov, week 1'): the first day of its window. None if it has no date.
   'Sep' belongs to the run-up to the rotation year, so it is the
   September before it, like Oct to Dec; Jan to Aug fall in the year after."""
   words = when.replace(",", "").split()
   part = words[0] if words[0] in PART else None
   if part:
      words = words[1:]
   if not words or words[0] not in MONTHS:
      return None
   m = MONTHS[words[0]]
   day = PART.get(part, 1)
   if len(words) > 1 and words[1].isdigit():
      day = int(words[1])
   y0 = G.year_start(year).year
   return dt.date(y0 if m >= 9 else y0 + 1, m, day)


def _id(*parts):
   return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:12]


def items(year, since=None):
   """Every reminder for a rotation year, in date order, as dicts with
   title, due (ISO date), notes, priority ('high' or '') and id. With
   `since`, drops those due before it. Undated tasks are left out."""
   out = []
   for t in G.tasks(year):
      d = task_date(year, t["when"])
      if d is None:
         continue
      out.append(dict(
         title=t["action"][0].upper() + t["action"][1:], due=d.isoformat(),
         notes=f'{t["units"]}\n(when: {t["when"]})',
         priority="high" if t["kind"] == "valve" else "",
         id=_id(year, "task", t["when"], t["action"])))
   # A valve day is both a task (with the reason) and a checklist line:
   # keep the task.
   valve_days = {r["due"] for r in out if r["priority"]}
   for d, st, what, why in G.rachio_edits(year):
      valve = "valve" in what or what.startswith(("open ", "shut "))
      if valve and d.isoformat() in valve_days:
         continue
      out.append(dict(
         title=(f"Bed L valves: {what}" if valve else
                f"Rachio station {st}: {what}"),
         due=d.isoformat(), notes=why,
         priority="high" if valve or "OFF" in what else "",
         id=_id(year, "rachio", d, st, what)))
   if since:
      out = [r for r in out if r["due"] >= since.isoformat()]
   out.sort(key=lambda r: r["due"])
   return out


# Runs in macOS's JavaScript for Automation. Reads the reminders as JSON
# from its argument, adds those whose tag is not already in the list, and
# prints what it did as JSON.
JXA = r"""
function run(argv) {
  const want = JSON.parse(argv[0]);
  const app = Application("Reminders");
  let list = app.lists.whose({name: want.list})();
  list = list.length ? list[0] : (() => {
    const l = app.List({name: want.list}); app.lists.push(l); return l; })();
  const bodies = list.reminders.body();
  const have = new Set();
  bodies.forEach(b => { const m = /garden-id: (\w+)/.exec(b || ""); if (m) have.add(m[1]); });
  const added = [];
  for (const r of want.items) {
    if (have.has(r.id)) continue;
    const [y, m, d] = r.due.split("-").map(Number);
    const when = new Date(y, m - 1, d, 9, 0, 0);
    const props = {name: r.title, body: r.notes + "\ngarden-id: " + r.id,
                   dueDate: when, remindMeDate: when};
    if (r.priority === "high") props.priority = 1;
    list.reminders.push(app.Reminder(props));
    added.push(r.id);
  }
  return JSON.stringify({added: added, had: [...have]});
}
"""


def push(rows, list_name=LIST):
   res = subprocess.run(
      ["osascript", "-l", "JavaScript", "-e", JXA,
       json.dumps(dict(list=list_name, items=rows))],
      capture_output=True, text=True)
   if res.returncode:
      msg = res.stderr.strip()
      if "-1743" in msg or "Not authorized" in msg:
         msg += ("\nAllow access in System Settings > Privacy & Security > "
                 "Reminders, then run this again.")
      sys.exit(msg)
   return json.loads(res.stdout)


def main():
   ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
   ap.add_argument("year", type=int, choices=[1, 2, 3, 4])
   ap.add_argument("--all", action="store_true",
                   help="include reminders dated before today")
   ap.add_argument("--list", default=LIST, help="Reminders list name")
   ap.add_argument("--dry-run", action="store_true",
                   help="print what would be added, change nothing")
   a = ap.parse_args()

   rows = items(a.year, None if a.all else dt.date.today())
   if a.dry_run:
      for r in rows:
         flag = "!" if r["priority"] else " "
         print(f'{r["due"]} {flag} {r["title"]}')
      print(f'\n{len(rows)} reminders for year {a.year} '
            f'({G.year_start(a.year):%b %Y} to {G.year_end(a.year):%b %Y})')
      return
   res = push(rows, a.list)
   added = set(res["added"])
   for r in rows:
      if r["id"] in added:
         print(f'added  {r["due"]}  {r["title"]}')
   print(f'\n{len(added)} added to "{a.list}", '
         f'{len(rows) - len(added)} were already there.')
   # Tagged reminders that no year of the plan produces any more.
   every = {r["id"] for y in (1, 2, 3, 4) for r in items(y)}
   stale = [h for h in res["had"] if h not in every]
   if stale:
      print(f"{len(stale)} reminders in the list are no longer in the plan "
            "(a log entry moved them): check them in Reminders.")


if __name__ == "__main__":
   main()
