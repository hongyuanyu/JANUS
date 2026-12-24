"""Fit independent windows without exposing OptiTrack positions to the solvers."""
import os
import sys
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "real_world"))

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
from importlib.metadata import version
import json
import platform
import time
import warnings

from run import Meter, Limit, solve
from flight import Flight, observations, read, verify, kinematic, LOW, WIDTH, K
import numpy as np
from scipy.optimize import least_squares

METHODS = ("JANUS", "CMA-ES", "TRF", "TRF-sparse", "DFO-LS", "L-BFGS-B", "Nelder-Mead")
STEPS = (1, 16, 32, 48, 63, 64, 65, 66, 80, 96, 126, 189, 252, 315, 420, 525, 630)


def jobs(folder, names, scenario):
    for name in names:
        log = read(folder, name)
        for section in range(len(log.edges)-1):
            yield (folder, name, section, scenario)


def fit(task, method, seed, budget):
    t0 = time.perf_counter()
    meter = Meter(task, budget)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("once")
        try:
            if not len(task.obs.y):
                msg = "No observations. Keep the common initial trajectory."
            elif method == "TRF-sparse":
                msg = least_squares(meter.vector, task.x0, jac_sparsity=task.pattern(),
                                    jac="2-point", bounds=(0., 1.), max_nfev=budget).message
            else:
                msg = solve(method, meter, seed)
        except Limit:
            msg = "budget"
    elapsed = time.perf_counter() - t0
    if meter.invalid or not 1 <= meter.n <= budget:
        raise ValueError("Invalid objective call or count")
    return dict(method=method, seed=seed, calls=meter.n, seconds=elapsed,
                stop="budget" if meter.n == budget else str(msg),
                warnings=sorted(set(str(w.message) for w in caught)), records=meter.records)


def window(job):
    folder, name, section, scenario = job
    log = read(folder, name)
    obs = observations(log, section, scenario == "gap")
    task = Flight(obs)
    result = dict(name=name, section=section, scenario=scenario, observations=len(obs.y),
                  duration=obs.duration, fits=[])
    if scenario == "warm":
        ekf = kinematic(obs)
        start = ekf(np.linspace(0, obs.duration, K))
        task.x0 = np.clip((start-LOW)/WIDTH, 0., 1.).ravel()
    for method in METHODS:
        for seed in range(5 if method in ("JANUS", "CMA-ES") else 1):
            result["fits"].append(fit(task, method, seed, STEPS[-1]))
    return result


def filename(job):
    folder, name, section, scenario = job
    tag = read(folder, name).tag
    return f"{scenario}_{tag}_{section}.json.gz"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--scenarios", nargs="+", choices=["regular", "gap", "warm"],
                   default=["regular", "gap"])
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    names = verify(args.data, args.fetch)
    args.out.mkdir(exist_ok=True, parents=True)
    deps = ["numpy", "scipy", "cmaes", "DFO-LS", "pandas", "optuna", "matplotlib"]
    env = {name: version(name) for name in deps}
    env.update(python=platform.python_version(), system=platform.system())
    (args.out / "environment.json").write_text(json.dumps(env, indent=2))
    todo = [j for s in args.scenarios for j in jobs(args.data, names, s)
            if not (args.out / filename(j)).exists()]
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(window, job): job for job in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            path = args.out / filename(futures[fut])
            tmp = path.with_suffix(".tmp")
            with gzip.open(tmp, "wt", encoding="utf8") as f:
                json.dump(fut.result(), f, allow_nan=False, separators=(",", ":"))
            tmp.replace(path)
            if i % 10 == 0 or i == len(todo):
                print(i, "/", len(todo), path.name, flush=True)


if __name__ == "__main__":
    main()
