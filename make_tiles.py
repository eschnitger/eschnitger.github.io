"""
Draw square art tiles for the Projects tile wall (mockup).

    .venv/bin/python make_tiles.py            # all projects
    .venv/bin/python make_tiles.py rootbeer   # just one

Each tile is the project's own data drawn as a field of simple shapes on
charcoal: circles, rotated squares, hexagons, arrows. No titles, no axes.
Writes projects/<name>/tile.png (1000x1000).
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, Polygon, RegularPolygon, Rectangle, Wedge

ROOT = Path(__file__).resolve().parent
PROJECTS = ROOT / "projects"

CHAR = "#232323"
EMBER = "#e4492a"
TEAL = "#3b8399"
WHITE = "#f2efe8"
GREY1 = "#9a9893"
GREY2 = "#5e5c58"
GREY3 = "#3a3936"
POOL = [EMBER, TEAL, WHITE, GREY1, GREY2]
HEAT = LinearSegmentedColormap.from_list("heat", [TEAL, GREY2, WHITE, EMBER])
GREYS = LinearSegmentedColormap.from_list("greys", [GREY3, GREY1, WHITE])


def _canvas():
    fig = plt.figure(figsize=(5, 5), dpi=200)
    fig.set_facecolor(CHAR)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor(CHAR)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_axis_off()
    return fig, ax


def _save(fig, project):
    out = PROJECTS / project / "tile.png"
    fig.savefig(out, facecolor=CHAR)
    plt.close(fig)
    print("wrote", out.relative_to(ROOT))


def _scale(s, lo=0.0, hi=1.0):
    s = np.asarray(s, dtype=float)
    return lo + (s - np.nanmin(s)) / (np.nanmax(s) - np.nanmin(s)) * (hi - lo)


def _grid(n, cols, pad=0.1):
    """Cell centres for n items in a square-ish grid inside the canvas."""
    rows = int(np.ceil(n / cols))
    step = (1 - 2 * pad) / max(cols, rows)
    x0 = 0.5 - step * (cols - 1) / 2
    y0 = 0.5 + step * (rows - 1) / 2
    return [(x0 + (i % cols) * step, y0 - (i // cols) * step) for i in range(n)], step


# HGridLayout: rotated squares --------------------------------------------------

def premier_league():
    # One diamond per season, sized and coloured by the champion-to-survivor gap.
    df = pd.read_csv(PROJECTS / "premier-league" / "pl_data_cache.csv")
    gap = (df["Title-Winning Points"] - df["Relegation Survival Points"]).to_numpy()
    fig, ax = _canvas()
    # Each season repeated as a column of four positions: champion, 2nd, 3rd, 4th
    cols = len(gap)
    centres, step = _grid(cols * cols, cols, pad=0.06)
    rng = np.random.default_rng(3)
    t = _scale(gap)
    for i, (x, y) in enumerate(centres):
        c = i % cols
        row = i // cols
        # Upper rows fill in only when the gap is wide: the divide grows upward.
        show = row / cols < 0.15 + 0.85 * t[c] + rng.normal(0, 0.06)
        if not show:
            continue
        size = step * (0.45 + 0.5 * t[c])
        colour = EMBER if t[c] > 0.75 and rng.random() < 0.55 else \
            TEAL if t[c] < 0.3 and rng.random() < 0.5 else \
            rng.choice([WHITE, WHITE, GREY1, GREY2])
        ax.add_patch(RegularPolygon((x, 1 - y), 4, radius=size * 0.72,
                                    orientation=0, color=colour, lw=0))
    _save(fig, "premier-league")


def road_paving():
    # One square per state: size is the 2024 share of outlay going to repaving,
    # colour is the change in that share since 2012.
    df = pd.read_csv(PROJECTS / "road-paving" / "data" / "processed" / "state_3r_outlay.csv")
    df["share"] = df["three_r_thousands"] / df["total_thousands"]
    wide = df.pivot(index="state", columns="year", values="share").dropna()
    first, last = wide.columns.min(), wide.columns.max()
    now, change = wide[last], wide[last] - wide[first]
    order = now.sort_values(ascending=False).index
    fig, ax = _canvas()
    centres, step = _grid(len(order), 8, pad=0.07)
    for (x, y), state in zip(centres, order):
        side = step * (0.35 + 0.6 * now[state] / now.max())
        d = change[state]
        colour = EMBER if d > 0.08 else TEAL if d < -0.08 else WHITE if d > 0 else GREY1
        ax.add_patch(RegularPolygon((x, y), 4, radius=side * 0.72, orientation=np.pi / 4 + d * 3,
                                    color=colour, lw=0))
    _save(fig, "road-paving")


# HHexLayout: hexagons -----------------------------------------------------------

def european_football_divide():
    # A hexagon of hexagons, one per league-season, shaded by the points gap.
    folder = PROJECTS / "european-football-divide" / "data"
    gaps = []
    for key in ["pl", "serie_a", "bundesliga", "ligue1", "la_liga"]:
        df = pd.read_csv(folder / f"{key}_data_cache.csv")
        g = (df["Title-Winning Points"] - df["Relegation Survival Points"]) * 38 / df["Matches"]
        gaps.extend(g.dropna().tolist())
    gaps = np.array(gaps)
    radius_cells = 8
    cells = [(q, r) for q in range(-radius_cells, radius_cells + 1)
             for r in range(-radius_cells, radius_cells + 1)
             if abs(q + r) <= radius_cells]
    rng = np.random.default_rng(7)
    vals = rng.choice(np.sort(gaps), size=len(cells), replace=len(cells) > len(gaps))
    # Wider gaps towards the top: the divide climbing over time.
    cells.sort(key=lambda c: (-c[1] + rng.normal(0, 4), c[0]))
    vals = np.sort(vals)[::-1]
    t = _scale(vals)
    size = 0.5 / (radius_cells * 1.85)
    fig, ax = _canvas()
    for (q, r), v in zip(cells, t):
        x = 0.5 + size * np.sqrt(3) * (q + r / 2)
        y = 0.5 + size * 1.5 * r
        colour = EMBER if v > 0.88 else WHITE if v > 0.62 else GREY1 if v > 0.4 else GREY2 if v > 0.2 else "#111111"
        ax.add_patch(RegularPolygon((x, y), 6, radius=size * 0.9, color=colour, lw=0))
    _save(fig, "european-football-divide")


def marriage_county():
    # No data yet: an orbiter. Pairs travel together on concentric orbits,
    # each trailing a fading arc.
    fig, ax = _canvas()
    rng = np.random.default_rng(11)
    for k in range(11):
        r = 0.06 + k * 0.036
        ax.add_patch(Circle((0.5, 0.5), r, fill=False, ec=GREY3, lw=0.6))
        a0 = rng.uniform(0, 2 * np.pi)
        for j, colour in enumerate((EMBER, TEAL)):
            a = a0 + j * 0.16
            trail = np.linspace(a - rng.uniform(0.8, 2.2), a, 40)
            ax.scatter(0.5 + r * np.cos(trail), 0.5 + r * np.sin(trail),
                       s=np.linspace(0.5, 9, 40), color=colour,
                       alpha=0.85, lw=0)
            ax.add_patch(Circle((0.5 + r * np.cos(a), 0.5 + r * np.sin(a)), 0.011,
                                color=colour if k % 3 else WHITE, lw=0, zorder=3))
    ax.add_patch(Circle((0.5, 0.5), 0.022, color=WHITE, lw=0))
    _save(fig, "marriage-county")


# HColorPool: circles ------------------------------------------------------------

def rootbeer():
    # 42 rankings (7 tasters x 6 root beers): one circle each, bigger is better.
    ranks = pd.DataFrame({
        "A&W": [3, 2, 1, 3, 3, 2, 2],
        "Mug": [5, 4, 2, 4, 4, 3, 5],
        "Summit": [1, 1, 4, 2, 1, 1, 1],
        "Virgil's": [4, 5, 6, 6, 5, 6, 3],
        "Weinhardt": [6, 6, 3, 5, 6, 5, 6],
        "Barq's": [2, 3, 5, 1, 2, 4, 4],
    })
    colours = dict(zip(ranks.columns, [WHITE, GREY1, EMBER, GREY2, GREY3, TEAL]))
    rng = np.random.default_rng(5)
    fig, ax = _canvas()
    items = [(b, r) for b in ranks for r in ranks[b]] * 2
    rng.shuffle(items)
    for brand, rank in items:
        x, y = rng.uniform(0.04, 0.96, 2)
        r = 0.012 + (7 - rank) ** 1.6 * 0.0075 * rng.uniform(0.7, 1.2)
        ax.add_patch(Circle((x, y), r, color=colours[brand], lw=0))
        if rng.random() < 0.15:
            ax.add_patch(Circle((x, y), r * 0.45, color=CHAR, lw=0))
    _save(fig, "rootbeer" if (PROJECTS / "rootbeer").exists() else "RootBeer")


def birth_wealth_income():
    # Bokeh of years: births in ember, income in white; translucent, overlapping.
    def fred(series):
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
        s = pd.read_csv(url, index_col=0, parse_dates=True).iloc[:, 0]
        return s.groupby(s.index.year).mean()

    df = pd.concat({"births": fred("SPDYNCBRTINUSA"),
                    "gdp": fred("A939RX0Q048SBEA")}, axis=1).dropna()
    t = _scale(df.index.to_numpy())
    b, g = _scale(df["births"]), _scale(df["gdp"])
    rng = np.random.default_rng(2)
    fig, ax = _canvas()
    for ti, bi, gi in zip(t, b, g):
        for _ in range(2):
            ax.add_patch(Circle((0.08 + 0.84 * ti + rng.normal(0, 0.03), 0.08 + 0.84 * bi + rng.normal(0, 0.05)),
                                0.03 + 0.06 * bi, color=EMBER, alpha=0.55, lw=0))
            ax.add_patch(Circle((0.08 + 0.84 * ti + rng.normal(0, 0.03), 0.08 + 0.84 * gi + rng.normal(0, 0.05)),
                                0.03 + 0.06 * gi, color=rng.choice([WHITE, "#f2b24a"]), alpha=0.5, lw=0))
    _save(fig, "birth-wealth-income")


def temperature_animation():
    # Ten years of daily highs in Pasadena as rings of dots, one ring per year.
    import datetime as dt
    import json
    import urllib.request

    last = dt.date.today().year - 1
    url = ("https://archive-api.open-meteo.com/v1/archive?latitude=34.1478&longitude=-118.1445"
           f"&start_date={last - 9}-01-01&end_date={last}-12-31"
           "&daily=temperature_2m_max&temperature_unit=fahrenheit&timezone=auto")
    with urllib.request.urlopen(url, timeout=60) as response:
        daily = pd.DataFrame(json.load(response)["daily"])
    daily["time"] = pd.to_datetime(daily["time"])
    hi = daily["temperature_2m_max"]
    t = np.clip((hi - hi.quantile(0.02)) / (hi.quantile(0.98) - hi.quantile(0.02)), 0, 1)
    fig, ax = _canvas()
    years = sorted(daily["time"].dt.year.unique())
    for k, year in enumerate(years):
        mask = daily["time"].dt.year == year
        doy = daily.loc[mask, "time"].dt.dayofyear.to_numpy()
        theta = np.pi / 2 - 2 * np.pi * (doy - 1) / 366
        tt = t[mask].to_numpy()
        smooth = pd.Series(tt).rolling(5, center=True, min_periods=1).mean().to_numpy()
        rad = 0.1 + 0.032 * k + 0.05 * (smooth - 0.5)
        keep = slice(None, None, 3)
        ax.scatter((0.5 + rad * np.cos(theta))[keep], (0.5 + rad * np.sin(theta))[keep],
                   s=(4 + 10 * tt ** 2)[keep], c=HEAT(tt)[keep], lw=0)
    _save(fig, "temperature-animation")


def garden_project():
    # Twelve months around a circle, one ring per drip zone, each cell shaded by
    # its crop coefficient; dormant months stay dark.
    sys.path.insert(0, str(PROJECTS / "GardenProject"))
    import garden_data as G

    fig, ax = _canvas()
    zones = [1, 2, 3, 5]
    colours = [EMBER, WHITE, TEAL, GREY1]
    for k, (st, col) in enumerate(zip(zones, colours)):
        z = G.rachio_zone(st, 1)
        r_out = 0.46 - k * 0.095
        for m, month in enumerate(z["months"]):
            start = 90 - (m + 1) * 30 + 1.5
            kc = month["kc"] if month["on"] else 0
            ax.add_patch(Wedge((0.5, 0.5), r_out, start, start + 27, width=0.08,
                               color=col if kc else GREY3, alpha=0.25 + 0.75 * kc if kc else 1, lw=0))
    _save(fig, "GardenProject")


# HMagneticField: arrows and paths -------------------------------------------------

def fastest_human():
    # One arrow per year since 1700, read like text: length and colour from the
    # log of the top speed, so the field wakes up in the 20th century.
    df = pd.read_csv(PROJECTS / "fastest-human" / "speed_peak_1700.csv")
    v = np.log10(df["speed_mph"].to_numpy())
    t = _scale(v)
    fig, ax = _canvas()
    centres, step = _grid(len(t), 18, pad=0.06)
    record = df["speed_mph"].diff().fillna(0) > 0   # years a new top speed was set
    for (x, y), ti, milestone in zip(centres, t, record):
        length = step * (0.55 + 0.4 * ti)
        angle = (1 - ti) * 1.4   # slow years droop, fast years point straight ahead
        dx, dy = np.cos(-angle) * length / 2, np.sin(-angle) * length / 2
        colour = EMBER if milestone else WHITE if ti > 0.45 else GREY1 if ti > 0.2 else GREY2
        ax.add_patch(Polygon([(x - dx - dy * 0.35, y - dy + dx * 0.35),
                              (x - dx + dy * 0.35, y - dy - dx * 0.35),
                              (x + dx, y + dy)], color=colour, lw=0))
    _save(fig, "fastest-human")


def ingenuity_flight_log():
    # All 72 flights as small multiples: each path scaled to fill its own cell,
    # takeoff in ember, landing in teal.
    folder = PROJECTS / "ingenuity-flight-log" / "data"
    paths = pd.read_csv(folder / "ingenuity_paths.csv")
    flights = [f for _, f in paths.groupby("flight_num")]
    fig, ax = _canvas()
    centres, step = _grid(len(flights), 9, pad=0.05)
    for (cx, cy), f in zip(centres, flights):
        x, y = f["east_m"].to_numpy(), f["north_m"].to_numpy()
        span = max(np.ptp(x), np.ptp(y), 1)
        k = step * 0.78 / span
        px = cx + (x - (x.max() + x.min()) / 2) * k
        py = cy + (y - (y.max() + y.min()) / 2) * k
        if span <= 1:   # hover flights: a ring
            ax.add_patch(Circle((cx, cy), step * 0.18, fill=False, ec=GREY1, lw=1))
        else:
            ax.plot(px, py, color=WHITE, lw=1.1, solid_capstyle="round")
        ax.scatter(px[:1], py[:1], s=14, color=EMBER, lw=0, zorder=3)
        ax.scatter(px[-1:], py[-1:], s=14, color=TEAL, lw=0, zorder=3)
    _save(fig, "ingenuity-flight-log")


def us_population_change():
    # One circle per year, 1901 to 2026, sized by population growth.
    # Fast years in teal, near-standstill years in ember.
    df = pd.read_csv(PROJECTS / "us-population-change" / "data" / "growth.csv")
    g = df["pct"].to_numpy(dtype=float)
    fig, ax = _canvas()
    centres, step = _grid(len(g), 11, pad=0.06)
    for (x, y), v in zip(centres, g):
        r = step * (0.09 + 0.38 * np.sqrt(max(v, 0) / g.max()))
        colour = EMBER if v < 0.55 else TEAL if v > 1.7 else WHITE if v > 1 else GREY1
        ax.add_patch(Circle((x, y), r, color=colour, lw=0))
    _save(fig, "us-population-change")


def witch_trials():
    # One circle per ten people. The officials come first, then the people they
    # pursued. Men in teal, women in ember, not known in grey.
    import json
    d = json.loads((PROJECTS / "witch-trials" / "data" / "data.json").read_text())
    colours = []
    for group, order in ((d["officials"], (1, 2)), (d["accused"], (0, 1, 2))):
        for sex in order:
            n = round(sum(p[1] == sex for p in group) / 10)
            colours += [(EMBER, TEAL, GREY1)[sex]] * n
    fig, ax = _canvas()
    centres, step = _grid(len(colours), 23, pad=0.06)
    for (x, y), colour in zip(centres, colours):
        ax.add_patch(Circle((x, y), step * 0.38, color=colour, lw=0))
    _save(fig, "witch-trials")


TILES = {
    "witch-trials": witch_trials,
    "us-population-change": us_population_change,
    "european-football-divide": european_football_divide,
    "GardenProject": garden_project,
    "ingenuity-flight-log": ingenuity_flight_log,
    "temperature-animation": temperature_animation,
    "marriage-county": marriage_county,
    "premier-league": premier_league,
    "fastest-human": fastest_human,
    "rootbeer": rootbeer,
    "birth-wealth-income": birth_wealth_income,
    "road-paving": road_paving,
}

if __name__ == "__main__":
    for name in sys.argv[1:] or TILES:
        TILES[name]()
