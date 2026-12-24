"""Serial timing of a fixed middle window. Excludes loading, scoring and plotting."""
from experiment import METHODS, fit
from flight import verify, read, observations, Flight, kinematic
import argparse
import csv
import time
from pathlib import Path


def measure(data, dest):
    rows = []
    for name in verify(data):
        log = read(data, name)
        if log.bad:
            continue
        section = (len(log.edges) - 1) // 2
        obs = observations(log, section, False)
        task = Flight(obs)
        t = time.perf_counter()
        kinematic(obs)
        elapsed = time.perf_counter() - t
        rows.append([log.tag, section, "EKF+RTS", 0, 0, elapsed])
        for cap in (63, 630):
            for m in METHODS:
                result = fit(task, m, 0, cap)
                rows.append([log.tag, section, m, cap, result["calls"], result["seconds"]])
    dest.mkdir(exist_ok=True, parents=True)
    with (dest / "timings.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["flight", "section", "method", "cap", "calls", "seconds"])
        writer.writerows(rows)
    print("Serial runs", len(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--dest", type=Path, default=Path("results"))
    args = p.parse_args()
    measure(args.data, args.dest)
