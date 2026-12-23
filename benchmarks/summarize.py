"""Validate the pairings and summarize two compare_defaults.py outputs."""
import csv
import sys
from math import inf
from statistics import median


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    by_key = {(r["task"], int(r["seed"])): r for r in rows}
    if len(by_key) != len(rows) or not rows:
        raise ValueError("Empty file or duplicate task and seed.")
    return by_key


def stats(rows):
    times = [int(row["hit"]) if row["hit"] else inf for row in rows]
    return [sum(t < inf for t in times), median(times), median(float(r["best"]) for r in rows)]


if __name__ == "__main__":
    left, right = map(load, sys.argv[1:3])
    if left.keys() != right.keys():
        raise ValueError("Mismatched cases.")
    for key, row in left.items():
        if any(row[k] != right[key][k] for k in ("budget", "target", "first")):
            raise ValueError(f"Mismatch for {key}")
    with open(sys.argv[3], "w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["task", "runs", "budget", "target",
                    "old_hits", "old_median_calls", "old_median_best",
                    "new_hits", "new_median_calls", "new_median_best",
                    "new_lower", "new_higher"])
        for task in dict.fromkeys(k[0] for k in left):
            keys = [k for k in left if k[0] == task]
            a, b = [[data[k] for k in keys] for data in (left, right)]
            delta = [float(y["best"]) - float(x["best"]) for x, y in zip(a, b)]
            w.writerow([task, len(keys), a[0]["budget"], a[0]["target"], *stats(a), *stats(b),
                        sum(t < 0 for t in delta), sum(t > 0 for t in delta)])
