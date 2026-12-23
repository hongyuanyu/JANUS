"""Validate matching case sets and compute full-budget and anytime BBOB summaries."""

import argparse
import csv
from itertools import product
from pathlib import Path

DIMS = (5, 10, 20, 40)
BUDGETS = (20, 50, 100, 200, 500, 1000)
GROUPS = [(1, 5), (6, 9), (10, 14), (15, 19), (20, 24)]


def load_bbob(directory, method, first_instance):
    rows = {}
    with (directory / f"{method}.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            key = tuple(int(row[k]) for k in ("d", "fid", "iid"))
            assert row["method"] == method and key not in rows
            hits = [int(row[f"targets{b}"]) for b in BUDGETS]
            assert hits == sorted(hits) and 0 <= min(hits) <= max(hits) <= 51
            calls = int(row["calls"])
            assert calls == (int(row["hit"]) if row["hit"] else max(BUDGETS) * key[0])
            for b, n in zip(BUDGETS, hits):
                assert (n == 51) == bool(row["hit"] and calls <= b * key[0])
            rows[key] = row
    assert set(rows) == set(product(DIMS, range(1, 25), range(first_instance, first_instance + 10)))
    return rows


def groups(data):
    yield "all", list(data.values())
    for d in DIMS:
        yield f"{d}D", [r for (dim, _, _), r in data.items() if dim == d]
    for lo, hi in GROUPS:
        yield f"f{lo}-{hi}", [r for (_, f, _), r in data.items() if lo <= f <= hi]
    for fid in range(1, 25):
        yield f"f{fid}", [r for (_, f, _), r in data.items() if f == fid]


def validate(directory, first_instance=101):
    versions = ("0.3.0", "0.3.1") if first_instance == 101 else ("cma-restart", "0.3.1", "0.3.2")
    methods = {name: load_bbob(directory, name, first_instance) for name in ("cma", *versions)}
    for key in methods["cma"]:
        for field in ("seed", "popsize", "init"):
            assert len({rows[key][field] for rows in methods.values()}) == 1, (key, field)
    with (directory / "bbob-summary.csv").open("w", newline="") as dest:
        writer = csv.writer(dest, lineterminator="\n")
        writer.writerow(
            [
                "method",
                "subset",
                "budget_per_dim",
                "cases",
                "solved",
                "targets_percent",
                "runtime_warning_cases",
                "overflows",
            ]
        )
        for name, data in methods.items():
            for group, rows in groups(data):
                for b in BUDGETS:
                    counts = [int(r[f"targets{b}"]) for r in rows]
                    coverage = 100 * sum(counts) / (51 * len(rows))
                    # Warning counts refer to the full run only.
                    warning_cases = (
                        sum(int(r["runtime"]) > 0 for r in rows) if b == max(BUDGETS) else ""
                    )
                    overflows = sum(int(r["overflows"]) for r in rows) if b == max(BUDGETS) else ""
                    writer.writerow(
                        [
                            name,
                            group,
                            b,
                            len(rows),
                            counts.count(51),
                            f"{coverage:.3f}",
                            warning_cases,
                            overflows,
                        ]
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--first-instance", type=int, choices=(101, 111), default=101)
    args = parser.parse_args()
    validate(args.directory, args.first_instance)
