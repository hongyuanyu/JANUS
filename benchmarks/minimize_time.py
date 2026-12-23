"""Measure fixed-budget calls to minimize on a cheap rotated quadratic."""

import csv
import os
import sys
from time import perf_counter

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

import janus_optuna


def measure(d, kind, budget, seed):
    rng = np.random.default_rng(72)
    rows = 4 if kind == "low_rank" else d
    matrix = rng.standard_normal((rows, d)) / np.sqrt(d)
    offset = matrix @ rng.uniform(-0.5, 0.5, d)

    def objective(x):
        errors = matrix @ x - offset
        return errors if kind != "scalar" else float(errors @ errors)

    start = perf_counter()
    result = janus_optuna.minimize(objective, [(-1.0, 1.0)] * d, max_evals=budget, seed=seed)
    elapsed = perf_counter() - start
    assert result.nfev == budget
    return [janus_optuna.__version__, kind, d, seed, budget, elapsed, result.fun]


if __name__ == "__main__":
    print(janus_optuna.__file__, flush=True)
    measure(10, "scalar", 100, 0)
    with open(sys.argv[1], "w", newline="") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(["version", "mode", "dim", "seed", "budget", "seconds", "best"])
        for d in (5, 20, 40):
            for kind in ("scalar", "residual"):
                rows = [measure(d, kind, 100 * d, seed) for seed in range(1, 8)]
                w.writerows(rows)
                print(d, kind, np.median([r[-2] for r in rows]), flush=True)
        for d in (100, 300):
            rows = [measure(d, "low_rank", 300, seed) for seed in range(1, 8)]
            w.writerows(rows)
            print(d, "low_rank", np.median([r[-2] for r in rows]), flush=True)
