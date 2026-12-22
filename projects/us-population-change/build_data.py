"""Download Census data and write the tidy CSVs + data.json used by build_page.py.

    python3 build_data.py        (needs CENSUS_API_KEY in the environment or ~/.Renviron)

Standard library only. Raw downloads are cached in data/raw/ (git-ignored).
Years are "years ending July 1" for population estimates, calendar survey years for ACS.
"""
import csv, json, os, re, urllib.request, zipfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "data" / "raw"
OUT = HERE / "data"
B = "https://www2.census.gov/programs-surveys/popest"
GROUPS = ["White", "Hispanic", "Black", "Asian", "Other"]

FILES = {
    "popclock.txt": f"{B}/tables/1900-1980/national/totals/popclockest.txt",
    "int2010.csv": f"{B}/tables/2000-2010/intercensal/national/us-est00int-02.csv",
    "int2020.xlsx": f"{B}/tables/2010-2020/intercensal/national/asrh/nc-est2020int-sr11h.xlsx",
    "sr2025.xlsx": f"{B}/tables/2020-2025/national/asrh/nc-est2025-sr11h.xlsx",
    "comp2019.xlsx": f"{B}/tables/2010-2019/national/asrh/nc-est2019-compn.xlsx",
    "totals2026.csv": f"{B}/datasets/2020-2026/state/totals/NST-EST2026-ALLDATA.csv",
    "monthly2026.xlsx": f"{B}/tables/2020-2026/national/totals/NA-EST2026-POP.xlsx",
    **{f"comp{y}.xlsx": f"{B}/tables/2020-{y}/national/asrh/nc-est{y}-compn.xlsx" for y in range(2021, 2026)},
    **{f"icen{y}.txt": f"{B}/tables/1990-2000/intercensal/st-co/stch-icen{y}.txt" for y in range(1990, 2000)},
}
ACS_YEARS = [y for y in range(2006, 2026) if y != 2020]   # no standard 2020 ACS; 2005 left out group quarters
ACS = {"White": "B07004H", "Hispanic": "B07004I", "Black": "B07004B", "Asian": "B07004D"}


def fetch(name):
    dest = RAW / name
    if not dest.exists():
        with urllib.request.urlopen(FILES[name], timeout=120) as r:
            data = r.read()
        dest.write_bytes(data)
    return dest


def xlsx(name):
    n = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    z = zipfile.ZipFile(RAW / name)
    ss = ["".join(t.text or "" for t in s.iter(n + "t")) for s in ET.fromstring(z.read("xl/sharedStrings.xml"))]
    rows = []
    for r in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).iter(n + "row"):
        row = []
        for c in r.iter(n + "c"):
            v = c.find(n + "v")
            if v is not None:
                row.append(ss[int(v.text)].strip() if c.get("t") == "s" else v.text)
        if row:
            rows.append(row)
    return rows


def acs_key():
    if os.environ.get("CENSUS_API_KEY"):
        return os.environ["CENSUS_API_KEY"]
    m = re.search(r'^CENSUS_API_KEY\s*=\s*["\']?(\w+)', (Path.home() / ".Renviron").read_text(), re.M)
    return m.group(1)


def fetch_acs(year):
    dest = RAW / f"acs{year}.json"
    if not dest.exists():
        cols = ",".join(f"{t}_006E,{t}_006M" for t in ACS.values())
        url = f"https://api.census.gov/data/{year}/acs/acs1?get={cols}&for=us:1&key={acs_key()}"
        with urllib.request.urlopen(url, timeout=60) as r:
            dest.write_bytes(r.read())
    head, row = json.loads(dest.read_text())
    d = dict(zip(head, row))
    return {g: (int(d[t + "_006E"]), int(d[t + "_006M"])) for g, t in ACS.items()}


def first_rows(rows, wanted):
    """First row for each label (both-sexes block comes first)."""
    out = {}
    for r in rows:
        if r[0] in wanted and r[0] not in out:
            out[r[0]] = [int(str(x).replace(",", "")) for x in r[1:] if x]
    return out


def shares_from(rows, white, black, asian, hisp, total, years, skip):
    f = first_rows(rows, {white, black, asian, hisp, total})
    pop = {}
    for i, y in enumerate(years):
        v = {"White": f[white][i + skip], "Hispanic": f[hisp][i + skip],
             "Black": f[black][i + skip], "Asian": f[asian][i + skip]}
        t = f[total][i + skip]
        v["Other"] = t - sum(v.values())
        pop[y] = v
    return pop


def nineties(year):
    """County file: year, fips, age, race-sex (1-2 W, 3-4 B, 5-6 AIAN, 7-8 API), ethnic (2 = Hispanic), pop.
    Races are bridged (no multiracial group) and Asian includes Pacific Islanders."""
    v = defaultdict(int)
    with open(RAW / f"icen{year}.txt") as fh:
        for line in fh:
            p = line.split()
            if len(p) < 6:
                continue
            rs, eth, n = int(p[3]), int(p[4]), int(p[5])
            v["Hispanic" if eth == 2 else ("White", "Black", "Other", "Asian")[(rs - 1) // 2]] += n
    return {g: v[g] for g in GROUPS}


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(fetch, FILES))
        arrivals = dict(zip(ACS_YEARS, ex.map(fetch_acs, ACS_YEARS)))

    # ---- population by group, mutually exclusive -------------------------------------------
    pop = {y: nineties(y) for y in range(1990, 2000)}
    r2010 = [[c.strip() for c in r] for r in csv.reader(open(RAW / "int2010.csv", encoding="latin1")) if r]
    pop.update(shares_from(r2010, "...White", "...Black", "...Asian", ".HISPANIC", "BOTH SEXES", range(2000, 2010), 1))
    names = ("...White", "...Black or African American", "...Asian", ".HISPANIC", "TOTAL POPULATION")
    pop.update(shares_from(xlsx("int2020.xlsx"), *names, range(2010, 2020), 1))
    pop.update(shares_from(xlsx("sr2025.xlsx"), *names, range(2020, 2026), 1))

    # ---- total growth ----------------------------------------------------------------------
    t26 = next(csv.DictReader(open(RAW / "totals2026.csv", encoding="latin1")))
    growth = {}
    for m in re.finditer(r"July 1, (\d{4})\s+([\d,]+)\s+(-?[\d,]+)\s+(-?[\d.]+)", (RAW / "popclock.txt").read_text()):
        y, p, ch = int(m[1]), int(m[2].replace(",", "")), int(m[3].replace(",", ""))
        if y <= 1990:
            growth[y] = (ch, 100 * ch / (p - ch))
    tot = {y: sum(v.values()) for y, v in pop.items() if y < 2020}
    tot.update({y: int(t26[f"POPESTIMATE{y}"]) for y in range(2020, 2027)})
    for y in range(1991, 2027):
        growth[y] = (tot[y] - tot[y - 1], 100 * (tot[y] / tot[y - 1] - 1))
    comp = {y: {"natural": int(t26[f"NATURALCHG{y}"]), "migration": int(t26[f"INTERNATIONALMIG{y}"])} for y in range(2021, 2027)}

    # ---- net migration by group, 2021-2025, all on the Vintage 2025 basis ------------------
    # Census publishes only the latest year by race. Earlier years are rebuilt as
    # (Vintage 2025 population change) - (births - deaths from that year's own table).
    lab = {"White": "WHITE ALONE, NOT HISPANIC", "Hispanic": "HISPANIC",
           "Black": "..Black or African American", "Asian": "..Asian", "Total": "TOTAL POPULATION"}
    plab = {"White": "...White", "Hispanic": ".HISPANIC", "Black": "..Black or African American",
            "Asian": "..Asian", "Total": "TOTAL POPULATION"}
    ct = {y: first_rows(xlsx(f"comp{y}.xlsx"), set(lab.values())) for y in range(2021, 2026)}
    c19 = first_rows(xlsx("comp2019.xlsx"), set(lab.values()))
    ser = first_rows(xlsx("sr2025.xlsx"), set(plab.values()))      # base, 2020..2025
    # columns: cumulative [change, natural, births, deaths, nim], annual [same five]
    net, natural, checks = {}, {}, []
    for g in lab:
        s = ser[plab[g]]
        for y in range(2021, 2026):
            nat = ct[y][lab[g]][6]
            natural.setdefault(y, {})[g] = nat
            net.setdefault(y, {})[g] = s[y - 2019] - s[y - 2020] - nat
        q_nat = ct[2021][lab[g]][1] - ct[2021][lab[g]][6]          # Apr-Jun 2020
        rebuilt = sum(net[y][g] for y in range(2021, 2026)) + (s[1] - s[0] - q_nat)
        # Births and deaths were later revised, so the rebuilt years miss the published total a little.
        # Spread that gap evenly over the 51 months before July 2024.
        gap = (ct[2025][lab[g]][4] - rebuilt) / 4.25
        for y in range(2021, 2025):
            net[y][g] = round(net[y][g] + gap)
        checks.append((g, "2025", net[2025][g], ct[2025][lab[g]][9]))
        checks.append((g, "Apr 2020-Jul 2025", rebuilt, ct[2025][lab[g]][4]))
    # April 2010 - July 2019 averages, per year
    avg2010s = {g: {"net": round(c19[lab[g]][4] / 9.25), "natural": round(c19[lab[g]][1] / 9.25)} for g in lab}
    print("group / period / rebuilt net migration / published")
    for g, p, a, b in checks:
        print(f"  {g:9}{p:20}{a:>11,}{b:>11,}  diff {a-b:>8,}")

    last = {g: {"births": ct[2025][lab[g]][7], "deaths": ct[2025][lab[g]][8], "net": ct[2025][lab[g]][9],
                "change": ct[2025][lab[g]][5]} for g in lab}

    # ---- Census monthly projection past July 2026 ------------------------------------------
    monthly, yr = [], None
    for r in xlsx("monthly2026.xlsx"):
        if re.fullmatch(r"\d{4}( \[1\])?", r[0]):
            yr = int(r[0][:4])
        elif r[0].startswith(".") and yr:
            monthly.append((yr, r[0].strip(".").split()[0], int(r[1])))

    def w(name, head, rows):
        with open(OUT / name, "w", newline="") as f:
            c = csv.writer(f, lineterminator="\n"); c.writerow(head); c.writerows(rows)
    w("population_by_group.csv", ["year", *GROUPS, "total"], [[y, *(pop[y][g] for g in GROUPS), sum(pop[y].values())] for y in sorted(pop)])
    w("growth.csv", ["year", "change", "pct"], [[y, c, round(p, 4)] for y, (c, p) in sorted(growth.items())])
    w("components.csv", ["year", "natural_increase", "net_migration"], [[y, c["natural"], c["migration"]] for y, c in comp.items()])
    w("arrivals_acs.csv", ["year", "group", "arrivals", "moe90"], [[y, g, *v] for y, d in arrivals.items() for g, v in d.items()])
    w("net_migration_by_group.csv", ["year", "group", "net_migration", "natural_change"], [[y, g, net[y][g], natural[y][g]] for y in net for g in lab])
    w("monthly_projection.csv", ["year", "month", "population"], monthly)
    json.dump({"groups": GROUPS, "pop": pop, "growth": {y: [c, round(p, 4)] for y, (c, p) in sorted(growth.items())},
               "comp": comp, "arrivals": arrivals, "net": net, "natural": natural, "avg2010s": avg2010s, "last": last, "total": tot},
              open(OUT / "data.json", "w"))
    return pop, growth, monthly


if __name__ == "__main__":
    pop, growth, monthly = main()
    for y in (1990, 1999, 2000, 2009, 2010, 2019, 2020, 2025):
        t = sum(pop[y].values()); print(y, f"{t:,}", {g: round(100 * v / t, 1) for g, v in pop[y].items()})
    print("lowest growth:", sorted((round(p, 3), y) for y, (c, p) in growth.items())[:6])
    print({y: round(growth[y][1], 2) for y in range(1988, 2027)})
    prev = None
    for y, m, p in monthly:
        if y >= 2027: print(y, m[:3], p, None if prev is None else p - prev, end=" | ")
        prev = p
    print()
