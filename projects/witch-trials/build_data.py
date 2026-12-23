"""Survey of Scottish Witchcraft + Leeson & Russ (2018) -> data/data.json. Standard library only.

Scottish survey: Goodare, Martin, Miller and Yeoman, https://doi.org/10.7488/ds/100 (CC BY 4.0)
Europe: https://github.com/JakeRuss/witch-trials (no licence stated, so only totals are kept here)
"""
import csv, io, json, re, urllib.request, zipfile
from collections import Counter, defaultdict
from pathlib import Path

H = Path(__file__).resolve().parent
RAW = H / "data/raw"
FILES = {"scottish_survey.zip": "https://datashare.ed.ac.uk/download/DS_10283_45.zip?v=d174f45f7cdabbe37c73fd8974e22342",
         "trials.csv": "https://raw.githubusercontent.com/JakeRuss/witch-trials/master/data/trials.csv",
         "figure2.csv": "https://raw.githubusercontent.com/JakeRuss/witch-trials/master/data/clean/figure2.csv"}
# People who authorized, investigated, prosecuted or judged. Witnesses to confessions are left out.
ROLES = {"Commissioner", "Investigator", "Minister", "Prosecutor", "Sheriff-depute", "Witch-pricker", "Chancellor", "Elder",
         "Bailie", "Sheriff", "Clerk", "Assessor (judge's assistant)", "Judge"}
# The survey does not record officials' sex. Every first name was read by eye: these are the ones that are not clearly a man's.
WOMEN_NAMES = {"Marie"}
UNCLEAR = {"", "J", "M", "G.", "Rayatons", "Florence", "Hay", "Tait", "Johnstone", "Irvine", "Hamilton", "Erskine", "Lorne"}
# Share of accused who were women: Levack, The Witch-Hunt in Early Modern Europe, 2nd ed. (1995), table reproduced by
# D. Luebke, University of Oregon. Its Scotland row repeats another table's figures, so it is dropped.
LEVACK = [["Bishopric of Basel", 9, 181], ["Essex, England", 23, 290], ["Southwestern Germany", 238, 1050], ["Northern France", 54, 232],
          ["Luxembourg", 13, 53], ["Geneva", 74, 240], ["Franche-Comté", 49, 153], ["Provence", 30, 73], ["Castile, Spain", 143, 324],
          ["Vaud, Switzerland", 325, 624], ["Finland", 316, 325], ["Burgundy", 83, 76], ["Russia", 93, 43], ["Iceland", 22, 2]]
PLACES = [["Scotland", "Protestant"], ["Vaud", "Protestant"], ["Neuchatel", "Protestant"], ["Geneve", "Protestant"],
          ["Lorraine", "Catholic"], ["Fribourg", "Catholic"], ["Lucerne", "Catholic"], ["Ellwangen", "Catholic"]]


def survey():
    outer = zipfile.ZipFile(RAW / "scottish_survey.zip")
    sql = outer.read("witches_schema.sql").decode("utf-8", "replace")
    kinds = "varchar|int|smallint|bit|text|timestamp|decimal|float|real|bool"
    cols = {m[1].lower(): re.findall(rf"^\s+(\w+) (?:{kinds})", m[2], re.M)
            for m in re.finditer(r"CREATE TABLE (\w+) \((.*?)\n\);", sql, re.S)}
    inner = zipfile.ZipFile(io.BytesIO(outer.read("witches_tables.zip")))
    path = {Path(n).name: n for n in inner.namelist()}

    def load(t):
        text = inner.read(path[f"WDB_{t}.txt"]).decode("utf-8-sig", "replace")
        rows, c = list(csv.reader(io.StringIO(text))), cols["wdb_" + t.lower()]
        assert all(len(r) == len(c) for r in rows), t
        return [dict(zip(c, r)) for r in rows]
    return load


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for n, u in FILES.items():
        if not (RAW / n).exists():
            urllib.request.urlretrieve(u, RAW / n)
    load = survey()
    year = {}
    for c in load("Case"):
        m = re.search(r"1[567]\d\d", c["Case_date"] or c["CaseStart_date"])
        if m:
            year[c["AccusedRef"]] = min(int(m[0]), year.get(c["AccusedRef"], 9999))
    accused = []
    for a in load("Accused"):
        name = " ".join(x for x in (a["M_Firstname"] or a["FirstName"], a["M_Surname"] or a["LastName"]) if x) or "Name not recorded"
        accused.append([name, {"Female": 0, "Male": 1}.get(a["Sex"], 2), year.get(a["AccusedRef"]), a["Res_county"]])
    accused.sort(key=lambda r: (r[1], r[2] or 9999, r[0]))

    people, roles = {p["PersonRef"]: p for p in load("Person")}, defaultdict(Counter)
    for x in load("Case_person"):
        if x["Involvement"] in ROLES and x["PersonRef"] in people:
            roles[x["PersonRef"]][x["Involvement"]] += 1
    officials = []
    for ref, r in roles.items():
        p = people[ref]; first = p["FirstName"].strip()
        # Titles only men held settle the unclear names (Mr then meant a university graduate)
        titled = re.search(r"\b(Sir|Earl|Lord|Laird|Mr|Captain|Major)\b", p["Title"]) or p["Occupation"] == "minister"
        sex = 0 if first in WOMEN_NAMES else 2 if first in UNCLEAR and not titled else 1
        if sex != 1 and first:
            print("check:", first, p["LastName"], "|", p["Title"], "|", p["Occupation"], "|", p["OtherDetails"], "|", p["Notes"][:90], "|", dict(r))
        name = " ".join(x for x in (first, p["LastName"]) if x) or p["Title"] or "Name not recorded"
        officials.append([name, sex, ", ".join(k.split(" (")[0].lower() for k, _ in r.most_common()), sum(r.values())])
    officials.sort(key=lambda r: (r[1], r[0]))

    tr = load("Trial"); f = sum(int(t["Female_accusers"] or 0) for t in tr); m = sum(int(t["Male_accusers"] or 0) for t in tr)
    n = sum((t["Female_accusers"] or "0") != "0" or (t["Male_accusers"] or "0") != "0" for t in tr)
    eu, place = Counter(), Counter()
    for r in csv.DictReader(open(RAW / "trials.csv", encoding="utf-8", errors="replace")):
        d = int(float(r["decade"])); eu[d] += int(float(r["tried"]))
        if d >= 1560:
            for k in {r["gadm.adm1"], r["city"]} & {p for p, _ in PLACES}:
                place[k] += int(float(r["tried"]))
    battles = {int(float(r["decade"])): int(float(r["battles"])) for r in csv.DictReader(open(RAW / "figure2.csv")) if r["battles"] != "NA"}
    out = {"accused": accused, "officials": officials, "accusers": [f, m, n], "levack": LEVACK,
           "europe": [[d, eu[d], battles.get(d, 0)] for d in range(1400, 1790, 10)], "places": [[p, k, place[p]] for p, k in PLACES]}
    json.dump(out, open(H / "data/data.json", "w"), ensure_ascii=False, separators=(",", ":"))
    print("accused", Counter(a[1] for a in accused), "officials", Counter(o[1] for o in officials), "accusers", f, m, n)
    print(out["places"], "europe total", sum(eu.values()), "1580-1669", sum(eu[d] for d in range(1580, 1670, 10)))
    print("busiest officials", sorted(officials, key=lambda o: -o[3])[:5]); print(Counter(a[2] for a in accused).most_common(6))


if __name__ == "__main__":
    main()
