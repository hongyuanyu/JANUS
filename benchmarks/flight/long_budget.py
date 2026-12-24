"""Long-budget sensitivity. Same seeds, initial states and losses as the main comparison."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import gzip
from pathlib import Path

from experiment import jobs, fit, filename
from flight import read, observations, Flight, interpolate, truth_grid, verify
import numpy as np
import pandas as pd


def long_run(job):
    folder, name, section, scenario = job
    log = read(folder, name)
    obs = observations(log, section, False)
    task = Flight(obs)
    ans = []
    for method in ("JANUS", "CMA-ES"):
        for seed in range(5):
            row = fit(task, method, seed, 6300)
            for budget in (630, 1260, 3150, 6300):
                n, value, z = next(rec for rec in reversed(row["records"]) if rec[0] <= budget)
                ans.append(dict(flight=log.tag, mode=log.mode, section=section, method=method,
                                seed=seed, budget=budget, best_at=n, loss=value,
                                point=z, seconds=row["seconds"]))
    return ans


def score(records, data, regular, dest):
    ids = {read(data, name).tag: name for name in verify(data) if not read(data, name).bad}
    groups = {}
    for row in records:
        groups.setdefault((row["flight"], row["section"]), []).append(row)
    values = []
    for (tag, section), rows in sorted(groups.items()):
        job = data, ids[tag], section, "regular"
        log = read(data, ids[tag])
        task = Flight(observations(log, section, False))
        grid, ref = truth_grid(log, section)
        with gzip.open(regular / filename(job), "rt", encoding="utf8") as f:
            ori = {(r["method"], r["seed"]): r["records"][-1] for r in json.load(f)["fits"]}
        assert len(rows) == 40
        for row in rows:
            z = np.asarray(row["point"])
            pred = interpolate(task.decode(z), grid, task.obs.duration)
            r = task.residual(z)
            np.testing.assert_allclose(r @ r, row["loss"], rtol=1.e-10)
            if row["budget"] == 630:
                n, value, point = ori[row["method"], row["seed"]]
                assert row["best_at"] == n
                np.testing.assert_allclose(z, point, atol=1.e-10)
                np.testing.assert_allclose(row["loss"], value, rtol=1.e-10)
            e = (pred - ref)**2
            values.append(dict(flight=tag, mode=log.mode, method=row["method"], seed=row["seed"],
                               budget=row["budget"], n=len(e), sq=e.sum(), loss=row["loss"]))
    assert len(values) == 4000 and len(groups) == 100
    raw = pd.DataFrame(values)
    agg = raw.groupby(["mode", "flight", "method", "budget", "seed"], as_index=False).sum()
    agg["rmse"] = np.sqrt(agg.sq / agg.n)
    agg.to_csv(dest / "long_by_seed.csv", index=False)
    by_flight = agg.groupby(["mode", "flight", "method", "budget"], as_index=False).rmse.median()
    by_flight.to_csv(dest / "long_by_flight.csv", index=False)
    print(by_flight.groupby(["method", "budget"]).rmse.mean().unstack().round(5))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--raw", type=Path, default=Path("runs"))
    p.add_argument("--dest", type=Path, default=Path("results"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    names = [name for name in verify(args.data) if "_BAD" not in name]
    args.dest.mkdir(exist_ok=True, parents=True)
    path = args.dest / "long_records.json.gz"
    if args.replay:
        with gzip.open(path, "rt", encoding="utf8") as f:
            rows = json.load(f)
    else:
        rows = []
        with ProcessPoolExecutor(args.workers) as pool:
            todo = list(jobs(args.data, names, "regular"))
            for i, batch in enumerate(pool.map(long_run, todo), 1):
                rows.extend(batch)
                if i % 10 == 0:
                    print(i, "/", len(todo), flush=True)
        with gzip.open(path, "wt", encoding="utf8") as f:
            json.dump(rows, f, allow_nan=False)
    score(rows, args.data, args.raw, args.dest)


if __name__ == "__main__":
    main()
