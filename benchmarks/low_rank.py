"""Paired rotated least-squares problems with hidden low-dimensional structure."""

import argparse
import csv
import hashlib
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np

import janus_optuna

NOISE = {"noise": 0.001, "noise3": 0.03}
TASKS = ("linear", "redundant", "scaled", "nonlinear", "curved", "boundary", *NOISE)
STRESS = tuple("stress_" + t for t in TASKS if t not in NOISE)
NOISE.update(dict.fromkeys(STRESS, 0.03))
DIMS = (32, 100, 300)
RANKS = (4, 12)
BUDGET = 300


def problem(task, dim, rank, seed):
    rng = np.random.default_rng(seed)
    basis = np.linalg.qr(rng.normal(size=(dim, rank)), mode="reduced")[0]
    target = rng.uniform(-0.6, 0.6, dim) @ basis
    mix = np.linalg.qr(rng.normal(size=(64, rank)), mode="reduced")[0]
    scales = np.geomspace(1.0, 1.0e-3, rank)

    def errors(x):
        u = x @ basis - target
        if task == "boundary":
            return x[:rank] - 0.98
        if task == "linear" or task in NOISE:
            return u
        if task == "redundant":
            return mix @ u
        if task == "scaled":
            return mix @ (scales * u)
        if task == "nonlinear":
            return mix @ (np.tanh(u) + 0.3 * (u - np.roll(u, 1)))
        if task == "curved":
            return np.tanh(2.0 * (mix @ u))
        raise ValueError(task)

    return errors


class Stop(Exception):
    pass


def case(spec):
    method, task, d, k, seed = spec
    errors = problem(task.removeprefix("stress_"), d, k, seed)
    base = errors(np.zeros(d))
    norm = float(base @ base)
    assert norm > 0.0
    target = 1.0e-4 if task in NOISE else 1.0e-8
    rng = np.random.default_rng(100000 + seed)
    noise = NOISE.get(task, 0.0) * np.sqrt(norm / len(base))
    first = hashlib.sha256()
    population = 4 + int(3 * np.log(d))
    trace = []
    obs = []

    def objective(x):
        if len(trace) >= BUDGET:
            raise Stop()
        if len(trace) < population:
            first.update(np.asarray(x, dtype="<f8").tobytes())
        assert x.shape == (d,) and np.isfinite(x).all() and np.max(np.abs(x)) <= 1.0
        r = errors(x)
        trace.append(float(r @ r) / norm)
        if noise:
            r = r + rng.normal(0.0, noise, len(r))
        obs.append(float(r @ r) / norm)
        return r

    if method == "trf":
        from scipy.optimize import least_squares

        try:
            least_squares(
                objective,
                np.zeros(d),
                jac="2-point",
                method="trf",
                bounds=(-1.0, 1.0),
                max_nfev=BUDGET,
            )
        except Stop:
            pass
    else:
        assert method == janus_optuna.__version__
        result = janus_optuna.minimize(
            objective, [(-1.0, 1.0)] * d, max_evals=BUDGET, seed=seed + 9000
        )
        assert result.nfev == len(trace) == BUDGET
        assert np.isclose(result.fun / norm, min(obs), atol=0.0, rtol=1.0e-10)
    best = np.minimum.accumulate(obs)
    incumbent = np.maximum.accumulate(
        np.where(obs < np.r_[np.inf, best[:-1]], np.arange(len(obs)), 0)
    )
    hits = np.flatnonzero(np.asarray(trace)[incumbent] <= target)
    row = {
        "method": method,
        "task": task,
        "d": d,
        "k": k,
        "seed": seed,
        "calls": len(trace),
        "initial": first.hexdigest(),
        "target": target,
        "hit": (int(hits[0]) + 1 if hits.size else ""),
        "returned": trace[int(np.argmin(obs))],
    }
    for b in (25, 50, 100, 200, 300):
        row[f"error{b}"] = trace[int(np.argmin(obs[:b]))]
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", nargs="?", default=janus_optuna.__version__,
                        choices=("trf", janus_optuna.__version__))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--start", type=int, default=8101)
    parser.add_argument("--output", type=Path, default=Path("."))
    parser.add_argument("--stress", action="store_true", help="Add 3% noise to all six systems.")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    jobs = [
        (args.method, t, d, k, seed)
        for seed in range(args.start, args.start + 10)
        for d in DIMS
        for k in RANKS
        for t in (STRESS if args.stress else TASKS)
    ]
    start = time.perf_counter()
    path = args.output / (args.method + ".csv")
    with ProcessPoolExecutor(args.workers) as pool, path.open("w", newline="") as stream:
        for i, row in enumerate(pool.map(case, jobs), 1):
            if i == 1:
                writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            if i % 36 == 0:
                stream.flush()
                print(i, len(jobs), round(time.perf_counter() - start, 1), flush=True)
