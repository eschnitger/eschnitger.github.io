"""Data for the policy, admissions and birthplace sections -> data/policy.json (run after build_data.py).

Census figures are downloaded; figures from other publishers are typed in below with their source.
"""
import csv, json, urllib.request
import build_data as b

BROOK = "https://www.brookings.edu/articles/macroeconomic-implications-of-immigration-flows-2025-2028-december-2026-update/"
# Brookings/AEI, December 2026: entries by route, thousands, calendar 2024 and 2025
ROUTES = [["Parole or border release", "1.4 million", "60,000"], ["Crossed without inspection", "310,000", "32,000–50,000"],
          ["Refugees", "105,000", "11,500"], ["Green cards issued abroad", "670,000", "572,000"],
          ["Temporary visas (work, study)", "2.17 million", "1.88 million"], ["All entries", "4.7 million", "2.6 million"],
          ["All departures", "2.5 million", "2.6–2.8 million"]]
# State Dept. arrivals; FY24-25 via Pew, FY26 via Axios / Immigration Analytics
REFUGEES = [["FY2024", 100034, None], ["FY2025", 38102, None], ["FY2026", 16292, 16287]]
# New York Times analysis of State Dept. data, as reported by Ashoori Law:
# immigrant visas issued Feb 2026 vs 2023-24 monthly average, percent
VISAS = [["Canada", 142], ["Mexico", 17], ["Western Europe", -16], ["Central America", -30], ["East Asia", -33], ["South America", -60],
         ["South Asia", -63], ["Middle East", -81], ["Eastern Europe", -84], ["Africa", -89], ["Central Asia", -99]]
# End dates: NYC Mayor's Office of Immigrant Affairs, updated Dec. 21, 2026
TPS = [["Afghanistan", "July 2025"], ["Cameroon", "Aug 2025"], ["Nepal", "Aug 2025"], ["Honduras", "Sept 2025"], ["Nicaragua", "Sept 2025"],
       ["Venezuela", "Oct 2025"], ["Yemen", "July 2026"], ["Syria", "July 2026"], ["Haiti", "Aug 2026"], ["Burma", "Aug 2026"],
       ["South Sudan", "Aug 2026"], ["Somalia", "Aug 2026"], ["Ethiopia", "Aug 2026"], ["Lebanon", "Feb 2027"], ["Sudan", "Feb 2027"]]


def acs_group(year, group):
    dest = b.RAW / f"{group}_{year}.json"
    if not dest.exists():
        base = f"https://api.census.gov/data/{year}/acs/acs1"
        with urllib.request.urlopen(f"{base}/groups/{group}.json", timeout=60) as r:
            labels = {k: v["label"] for k, v in json.load(r)["variables"].items()}
        with urllib.request.urlopen(f"{base}?get=group({group})&for=us:1&key={b.acs_key()}", timeout=60) as r:
            head, row = json.load(r)
        dest.write_text(json.dumps([labels, dict(zip(head, row))]))
    labels, d = json.loads(dest.read_text())
    out = {}
    for k, v in d.items():
        if k.startswith(group) and k.endswith("E") and k in labels and v:
            m = d.get(k[:-1] + "M")
            out[labels[k].split("!!")[-1].strip(":")] = (int(v), max(0, int(m or 0)))
    return out


def main():
    a, c = acs_group(2024, "B05006"), acs_group(2025, "B05006")
    births = {}
    for n in c:
        if n in a and a[n][0]:
            births["Burma" if n == "Burma (Myanmar)" else n] = {"y24": a[n][0], "y25": c[n][0], "chg": c[n][0] - a[n][0], "moe": round((a[n][1] ** 2 + c[n][1] ** 2) ** .5)}
    states = [{"n": r["NAME"], "p24": int(r["POPESTIMATE2024"]), "p26": int(r["POPESTIMATE2026"]), "y24": int(r["INTERNATIONALMIG2024"]), "y25": int(r["INTERNATIONALMIG2025"]), "y26": int(r["INTERNATIONALMIG2026"])}
              for r in csv.DictReader(open(b.RAW / "totals2026.csv", encoding="latin1")) if r["SUMLEV"] == "040" and r["NAME"] != "Puerto Rico"]
    # everyone who lived abroad a year earlier: the seven race tables add up to all residents
    tot = {y: sum(acs_group(y, "B07004" + x)["Moved from abroad"][0] for x in "ABCDEFG") for y in (2024, 2025)}
    json.dump({"routes": ROUTES, "refugees": REFUGEES, "visas": VISAS, "tps": TPS, "births": births, "states": states, "arrTotal": tot},
              open(b.OUT / "policy.json", "w"))
    with open(b.OUT / "birthplace_change.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["birthplace", "2024", "2025", "change", "moe90"])
        w.writerows([n, v["y24"], v["y25"], v["chg"], v["moe"]] for n, v in sorted(births.items(), key=lambda kv: kv[1]["chg"]))
    with open(b.OUT / "state_net_migration.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["state", "population_2024", "population_2026", "2024", "2025", "2026"]); w.writerows(s.values() for s in states)
    print("arrivals total", tot, "| negative 2026:", sum(s["y26"] < 0 for s in states), "2025:", sum(s["y25"] < 0 for s in states))
    for n, _ in TPS:
        v = births.get(n); print(n, v and (v["y24"], v["chg"], v["moe"], round(100 * v["chg"] / v["y24"], 1)))
    print("clear falls:", [(n, v["chg"], round(100 * v["chg"] / v["y24"])) for n, v in sorted(births.items(), key=lambda kv: kv[1]["chg"]) if v["chg"] < -v["moe"]])
    print("clear rises:", [(n, v["chg"]) for n, v in sorted(births.items(), key=lambda kv: -kv[1]["chg"]) if v["chg"] > v["moe"]][:22])


if __name__ == "__main__":
    main()
