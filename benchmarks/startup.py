"""Time initialization through the last score of the first population."""

import csv
import hashlib
import os
import sys
from time import perf_counter

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import janus_optuna


def measure(dim, seed, distinct):
    bounds = [(-v, v) for v in np.linspace(1.0, 2.0, dim)] if distinct else [(-1.0, 1.0)] * dim
    population = 4 + int(3 * np.log(dim))
    seen = []

    def objective(x):
        seen.append(x)
        return float(x @ x)

    start = perf_counter()
    result = janus_optuna.minimize(objective, bounds, max_evals=population, seed=seed)
    elapsed = perf_counter() - start
    assert result.nfev == len(seen) == population
    digest = hashlib.sha256(np.asarray(seen, dtype="<f8").tobytes()).hexdigest()
    return (janus_optuna.__version__, dim, distinct, seed, population, elapsed, digest)


if __name__ == "__main__":
    print(janus_optuna.__file__, flush=True)
    measure(100, 0, False)
    with open(sys.argv[1], "w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            ["version", "dim", "distinct_bounds", "seed", "population", "seconds", "initial"]
        )
        for d in (10, 100, 500, 1000):
            for distinct in (False, True):
                rows = [measure(d, k, distinct) for k in range(1, 12)]
                writer.writerows(rows)
                print(d, distinct, np.median([row[-2] for row in rows]), flush=True)
