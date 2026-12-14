# Garden plan — Altadena 91104, zone 10b

Three raised beds (L split into L1/L2, M, S) on a four-year rotation grouped
by water need, a fixed 8 x 20 ft vine annex, and a container station for
peppers. Drip rates and run times are derived from measured lateral spacing.

| File | Holds |
|---|---|
| `garden_data.py` | Everything you edit: bed geometry, rotation, water targets, varieties, layouts, task calendar |
| `garden_sheets.py` | Drawing only; every number comes from `garden_data` |

```bash
pip install matplotlib
python garden_data.py             # summary table
python garden_data.py --tasks 1   # year-one task list
python garden_sheets.py --scale-denom 16   # PDF + PNG/SVG into garden_out/
```

`garden_out/` is generated and not tracked.

`archive/` keeps superseded versions: the original single-file `main.py`,
the first standalone `schematic.py` (0.5 gph assumptions, out of date), and
`generalized/`, a config-driven version (`garden.json` + solvers) that was
set aside in favour of the fixed script.
