"""Recompute all saved objective records, then score in the original OptiTrack frame."""
import argparse
import gzip
import json
from pathlib import Path
import time

from experiment import STEPS, METHODS, jobs, filename
from flight import (verify, read, observations, Flight, truth_grid, kinematic,
                    interpolate, LOW, WIDTH, K)
import numpy as np
import pandas as pd


def window_score(job, raw, replay, trajectories):
    folder, name, section, scenario = job
    log = read(folder, name)
    obs = observations(log, section, scenario == "gap")
    task = Flight(obs)
    assert raw["name"] == name and raw["section"] == section and raw["scenario"] == scenario
    assert len(obs.y) == raw["observations"] and np.isclose(raw["duration"], obs.duration)
    assert scenario != "gap" or np.all(np.abs(obs.t - obs.duration/2) >= .75 - 1.e-12)
    base = dict(flight=log.tag, mode=log.mode, path=log.path, flagged=log.bad,
                section=section, scenario=scenario, n_obs=len(obs.y))
    est = kinematic(obs)
    if scenario == "warm":
        start = est(np.linspace(0, obs.duration, K))
        task.x0 = np.clip((start-LOW)/WIDTH, 0., 1.).ravel()
    query, ref = truth_grid(log, section)
    middle = np.abs(query - obs.duration*.5) < .75
    assert len(query) and middle.any()
    results = []
    runs = []

    def evaluate(method, seed, budget, pos, value=np.nan, ratio=np.nan):
        assert np.isfinite(pos).all()
        e = (pos-ref)**2
        results.append(dict(**base, method=method, seed=seed, budget=budget, n=len(query),
                            xy_sq=e[:, :2].sum(), z_sq=e[:, 2].sum(),
                            gap_n=int(middle.sum()), gap_sq=e[middle].sum(),
                            loss=value, ratio=ratio))
        if seed == 0 and (budget in (0, 63, 630)) and method in (
                "EKF", "RTS", "JANUS", "CMA-ES", "TRF", "TRF-sparse", "DFO-LS"):
            trajectories[f"{method}_{budget}"] = pos

    trajectories.update(truth=ref, time=query+log.edges[section], gap=middle)
    evaluate("EKF", 0, 0, est(query))
    evaluate("RTS", 0, 0, est(query, smooth=True))
    expected = {(m, i) for m in METHODS for i in range(5 if m in ("JANUS", "CMA-ES") else 1)}
    for fit in raw["fits"]:
        method, seed, n = fit["method"], fit["seed"], fit["calls"]
        expected.remove((method, seed))
        records = fit["records"]
        steps, values, pts = map(np.asarray, zip(*records))
        assert steps[0] == 1 and (np.diff(steps) > 0).all() and steps[-1] <= n <= STEPS[-1]
        assert (np.diff(values) < 0).all() and (pts >= 0).all() and (pts <= 1).all()
        np.testing.assert_allclose(pts[0], task.x0, rtol=1.e-10, atol=1.e-12)
        if replay:
            reproduced = np.array([r @ r for r in map(task.residual, pts)])
            np.testing.assert_allclose(reproduced, values, rtol=1.e-10, atol=1.e-11)
        half = next((i for i, v, _ in records if v <= values[0]/2), np.inf) if values[0] else np.inf
        runs.append(dict(**base, method=method, seed=seed, calls=n, seconds=fit["seconds"],
                         half=half, updates=len(values), initial=values[0], best=values[-1],
                         stop=fit["stop"], warnings=" | ".join(fit["warnings"])))
        for budget in STEPS:
            j = np.searchsorted(steps, budget, side="right") - 1
            pos = interpolate(task.decode(pts[j]), query, obs.duration)
            ratio = values[j] / values[0] if values[0] else np.nan
            evaluate(method, seed, budget, pos, values[j], ratio)
    assert not expected
    return runs, results


def summarize(table, dest):
    flight_key = ["scenario", "flagged", "mode", "path", "flight", "method", "budget"]
    cols = ["n", "xy_sq", "z_sq", "gap_n", "gap_sq", "n_obs"]
    summed = table.groupby(flight_key + ["seed"], as_index=False)[cols].sum()
    summed["rmse"] = np.sqrt((summed.xy_sq + summed.z_sq) / summed.n)
    summed["xy"] = np.sqrt(summed.xy_sq / summed.n)
    summed["z"] = np.sqrt(summed.z_sq / summed.n)
    summed["middle"] = np.sqrt(summed.gap_sq / summed.gap_n)
    assert np.isfinite(summed.rmse).all()
    # Check identical starts for every algorithm, including all seeds.
    initial = summed[summed.budget == 1].groupby(["scenario", "flight"]).rmse
    assert np.max(initial.max()-initial.min()) < 1.e-10
    summed.to_csv(dest / "by_seed.csv", index=False)
    scores = ["rmse", "xy", "z", "middle"]
    per = summed.groupby(flight_key, as_index=False)[scores].median()
    per.to_csv(dest / "by_flight.csv", index=False)
    report = []
    for flag, subset in per.groupby("flagged"):
        groups = [("all", subset), *subset.groupby("mode")] if not flag else [("tdoa", subset)]
        for mode, group in groups:
            key = ["scenario", "method", "budget"]
            for (scenario, method, budget), g in group.groupby(key):
                report.append(dict(scenario=scenario, flagged=flag, mode=mode, method=method,
                                   budget=budget, flights=len(g), **g[scores].mean().to_dict(),
                                   median=g.rmse.median(), worst=g.rmse.max()))
    pd.DataFrame(report).to_csv(dest / "summary.csv", index=False)
    return per


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--raw", type=Path, default=Path("runs"))
    p.add_argument("--dest", type=Path, default=Path("results"))
    p.add_argument("--scenarios", nargs="+", default=["regular", "gap", "warm"])
    p.add_argument("--quick", action="store_true", help="Skip objective record replay")
    args = p.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    names = verify(args.data)
    t0 = time.perf_counter()
    runs, results, traces, manifest = [], [], {}, []
    for name in names:
        log = read(args.data, name)
        manifest.append(dict(name=name, flight=log.tag, mode=log.mode, path=log.path, flagged=log.bad,
                             length=log.times[-1], windows=len(log.edges)-1,
                             fresh=log.raw_count, filtered=log.rejected))
    pd.DataFrame(manifest).to_csv(args.dest / "flights.csv", index=False)
    for scenario in args.scenarios:
        for job in jobs(args.data, names, scenario):
            with gzip.open(args.raw / filename(job), "rt", encoding="utf8") as f:
                raw = json.load(f)
            traj = {}
            rows, errors = window_score(job, raw, not args.quick, traj)
            runs.extend(rows)
            results.extend(errors)
            key = f"{scenario}_{rows[0]['flight']}_{job[2]}_"
            for k, v in traj.items():
                traces[key + k] = v
        print(scenario, len(runs), "runs", round(time.perf_counter()-t0, 1), "seconds", flush=True)
    runs = pd.DataFrame(runs)
    table = pd.DataFrame(results)
    runs.to_csv(args.dest / "runs.csv.gz", index=False)
    table.to_csv(args.dest / "windows.csv.gz", index=False)
    np.savez_compressed(args.dest / "tracks.npz", **traces)
    summarize(table, args.dest)
    print("Visits to best-so-far points:", runs.updates.sum(), "replay", not args.quick)


if __name__ == "__main__":
    main()
