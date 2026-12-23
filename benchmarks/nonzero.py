"""Test residual search with inconsistent equations and an irreducible loss."""

import argparse
import csv
import hashlib
import os
from concurrent.futures import ProcessPoolExecutor

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

import janus_optuna

TASKS = ("saturation", "chain", "jitter", "outliers")
DIMS = (6, 12, 24)
START = 18101


def case(job):
    task, d, seed = job
    rng = np.random.default_rng(seed)
    target = rng.uniform(-0.5, 0.5, d)
    rotation = np.linalg.qr(rng.normal(size=(d, d)))[0]
    mix = np.linalg.qr(rng.normal(size=(2 * d, 2 * d)))[0]
    budget = 80 * d
    first = hashlib.sha256()
    history = []

    def signal(x):
        z = rotation @ (x - target)
        if task == "chain":
            return np.r_[z, 3 * (z[1:] - z[:-1]**2)]
        return np.tanh(2 * z)

    scale = np.linalg.norm(signal(np.zeros(d)))

    def objective(x):
        if len(history) < 4 + int(3 * np.log(d)):
            first.update(np.asarray(x, dtype="<f8").tobytes())
        assert np.isfinite(x).all() and np.max(np.abs(x)) <= 1.0
        # This orthogonal channel contributes a constant 0.25 to the loss.
        z = signal(x) / scale
        errors = mix[:, :len(z)] @ z + 0.5 * mix[:, -1]
        if task == "jitter" or (task == "outliers" and rng.random() < 0.05):
            sigma = 0.01 if task == "jitter" else 0.20
            errors += rng.normal(0, sigma / np.sqrt(2 * d), 2 * d)
        history.append((float(errors @ errors), float(z @ z)))
        return errors

    result = janus_optuna.minimize(objective, [(-1, 1)] * d, max_evals=budget, seed=seed)
    assert result.nfev == len(history) == budget
    observed, excess = np.array(history).T
    assert result.fun == observed.min()
    assert np.isclose(excess[observed.argmin()], np.linalg.norm(signal(result.x) / scale)**2)
    incumbent = np.maximum.accumulate(
        np.where(observed < np.r_[np.inf, np.minimum.accumulate(observed)[:-1]],
                 np.arange(budget), 0)
    )
    threshold = 1e-4 if task == "jitter" else 1e-6
    hits = np.flatnonzero(excess[incumbent] <= threshold)
    return dict(method=janus_optuna.__version__, task=task, d=d, seed=seed, calls=budget,
                initial=first.hexdigest(), target=threshold, hit=int(hits[0] + 1) if hits.size else "",
                returned=excess[observed.argmin()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--start", type=int, default=START)
    args = parser.parse_args()
    seeds = range(args.start, args.start + 10)
    jobs = [(t, d, s) for t in TASKS for d in DIMS for s in seeds]
    with ProcessPoolExecutor(4) as pool, open(args.output, "w", newline="") as stream:
        for i, row in enumerate(pool.map(case, jobs)):
            if not i:
                writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
