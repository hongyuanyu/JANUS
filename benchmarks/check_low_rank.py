"""Validate the paired CSVs and recompute success and first-hit statistics."""

import csv
import itertools
import math
import statistics
import sys
from pathlib import Path

from low_rank import BUDGET, DIMS, NOISE, RANKS, TASKS


def read(folder, method):
    with (folder / f"{method}.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    cases = {(r["task"], int(r["d"]), int(r["k"]), int(r["seed"])): r for r in rows}
    assert len(rows) == len(cases)
    assert set(cases) == set(itertools.product(TASKS, DIMS, RANKS, range(8101, 8111)))
    for r in rows:
        assert r["method"] == method
        assert 0 < int(r["calls"]) <= BUDGET
        assert not r["hit"] or 1 <= int(r["hit"]) <= int(r["calls"])
        assert float(r["target"]) == (1e-4 if r["task"] in NOISE else 1e-8)
        assert r["returned"] == r["error300"] and math.isfinite(float(r["returned"]))
        if method != "trf":
            assert int(r["calls"]) == BUDGET
    return cases


def solved(row, budget=300):
    return float(row[f"error{budget}"]) <= float(row["target"])


if __name__ == "__main__":
    path = Path(sys.argv[1])
    old, new, trf = (read(path, name) for name in ("0.3.3", "0.3.4", "trf"))
    assert all(old[k]["initial"] == new[k]["initial"] for k in old)
    print("old only", sum(solved(old[k]) and not solved(new[k]) for k in old))
    print("new only", sum(solved(new[k]) and not solved(old[k]) for k in old))
    print("method group n solved@25/50/100/200/300 median_first_hit median_final_error")
    for cases in (old, new, trf):
        for group in ("all", *TASKS, *DIMS):
            selected = [v for (t, d, _, _), v in cases.items() if group in ("all", t, d)]
            counts = [sum(solved(r, b) for r in selected) for b in (25, 50, 100, 200, 300)]
            first = statistics.median(float(r["hit"] or "inf") for r in selected)
            final = statistics.median(float(r["returned"]) for r in selected)
            print(selected[0]["method"], group, len(selected), *counts, first, final)
