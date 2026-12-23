"""Measure full, fixed-budget Optuna studies on cheap synthetic residuals."""
import csv
import os
import sys
from time import perf_counter

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import optuna

import janus_optuna
from janus_optuna import JanusSampler


def measure(d, m, budget, seed):
    rng = np.random.default_rng(18)
    a = rng.standard_normal((m, d)) / np.sqrt(d)
    b = a @ rng.uniform(-.5, .5, d)

    def objective(trial):
        x = np.array([trial.suggest_float(f"x{i}", -1., 1.) for i in range(d)])
        residual = a @ x - b
        trial.set_user_attr("signed_residuals", residual.tolist())
        return float(residual @ residual)

    start = perf_counter()
    sampler = JanusSampler(seed=seed)
    study = optuna.create_study(sampler=sampler)
    study.optimize(objective, n_trials=budget)
    elapsed = perf_counter() - start
    opt = sampler.optimizer_dict[0]
    assert opt._n_injected > 0 and len(study.get_trials(deepcopy=False)) == budget
    return [janus_optuna.__version__, d, m, seed, budget, elapsed, study.best_value]


if __name__ == "__main__":
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    print(janus_optuna.__file__, flush=True)
    measure(10, 10, 90, 42)
    with open(sys.argv[1], "w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["version", "parameters", "residuals", "seed", "budget", "seconds", "best"])
        for d, m, budget in [(10, 10, 160), (100, 20, 160), (500, 50, 160)]:
            rows = [measure(d, m, budget, seed) for seed in range(31, 36)]
            w.writerows(rows)
            stream.flush()
            print(d, np.median([row[-2] for row in rows]), flush=True)
