"""Check the paired cases, budgets and baseline invariants for JANUS 0.3.7."""

import argparse
import csv
import math
from itertools import product
from pathlib import Path
from statistics import median

from check_low_rank import read
from low_rank import STRESS, TASKS
from nonzero import DIMS, START, TASKS as NONZERO
from validate_bbob import load_bbob

VERSIONS = ("0.3.5", "0.3.7")


def records(path, keys, grid):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = {tuple(r[k] for k in keys): r for r in rows}
    expected = {tuple(map(str, k)) for k in product(*grid)}
    assert len(rows) == len(result) and result.keys() == expected
    return result


def compare(label, datasets, score="returned", hit="hit", group="task"):
    old, new = datasets
    assert old.keys() == new.keys()
    for key, a in old.items():
        b = new[key]
        for field in ("seed", "initial", "first", "target"):
            if field in a:
                assert a[field] == b[field]
        for row in (a, b):
            threshold = float(row.get("target", 1e-8))
            assert math.isfinite(float(row[score])) and float(row[score]) >= 0
            if row[hit]:
                assert 1 <= int(row[hit]) <= int(row["calls"])
            if float(row[score]) <= threshold:
                assert row[hit]
    for name in ["all", *sorted({r[group] for r in old.values()})]:
        keys = [k for k in old if name in ("all", old[k][group])]
        solved = [
            {k for k in keys if float(data[k][score]) <= float(data[k].get("target", 1e-8))}
            for data in datasets
        ]
        times = [median(float(data[k][hit] or "inf") for k in keys) for data in datasets]
        print(label, name, len(keys), *map(len, solved), len(solved[0] - solved[1]),
              len(solved[1] - solved[0]), *times)


def totals(suite, datasets, score="returned", hit="hit"):
    for v, rows in zip(VERSIONS, datasets):
        solved = sum(float(r[score]) <= float(r.get("target", 1e-8)) for r in rows)
        first = median(float(r[hit] or "inf") for r in rows)
        calls = sum(int(r["calls"]) for r in rows)
        print(suite, v, solved, "/", len(rows), "median first", first, "calls", calls)


def check(folder, combined, confirm=False):
    offset = 5000 if confirm else 0
    print("suite group n old new lost gained median_first_old median_first_new")
    for name, start, tasks in (("holdout", 15101, TASKS), ("stress", 16101, STRESS),
                               ("replicate", 17101, STRESS)):
        datasets = [read(folder / name, v, start + offset, tasks) for v in VERSIONS]
        compare(name, datasets)
        for dest, data in zip(combined["holdout" if name == "holdout" else "stress"], datasets):
            dest.extend(data.values())

    nz = []
    seeds = range(START + offset, START + offset + 10)
    for suffix in ("035", "037"):
        rows = records(folder / f"nonzero{suffix}.csv", ("task", "d", "seed"),
                       (NONZERO, DIMS, seeds))
        for row in rows.values():
            assert int(row["calls"]) == 80 * int(row["d"])
            assert float(row["target"]) == (1e-4 if row["task"] == "jitter" else 1e-6)
        nz.append(rows)
    compare("nonzero", nz)
    for dest, data in zip(combined["nonzero"], nz):
        dest.extend(data.values())
    starts = (91, 101) if confirm else (61, 81)
    for name, start in zip(("minpack", "repeat"), starts):
        mp = []
        for suffix in ("035", "037"):
            rows = records(folder / f"{name}{suffix}.csv", ("method", "fid", "dim", "rep"),
                           (("cma", "scalar", "residual", "trf"), range(8, 15),
                            (8, 16, 32), range(start, start + 10)))
            for row in rows.values():
                limit = 200 * int(row["dim"])
                assert 0 < int(row["calls"]) <= limit
                if row["method"] != "trf":
                    assert int(row["calls"]) == int(row["hit8"] or limit)
            mp.append(rows)
        for key in mp[0]:
            if key[0] != "residual":
                assert mp[0][key] == mp[1][key]
        datasets = [{k: v for k, v in data.items() if k[0] == "residual"} for data in mp]
        compare(name, datasets, "best200", "hit8", "fid")
        for dest, data in zip(combined["minpack"], datasets):
            dest.extend(data.values())

    if confirm:
        return
    old, new = [load_bbob(folder / "bbob", v, 121) for v in VERSIONS]
    assert all(dict(row, method=VERSIONS[1]) == new[k] for k, row in old.items())
    print("BBOB identical rows apart from version", len(old))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    combined = {name: ([], []) for name in ("holdout", "stress", "nonzero", "minpack")}
    check(folder, combined)
    if (folder / "confirm").exists():
        print("Additional seeds")
        check(folder / "confirm", combined, confirm=True)
    for name in ("holdout", "stress", "nonzero"):
        totals(name, combined[name])
    totals("minpack", combined["minpack"], "best200", "hit8")
