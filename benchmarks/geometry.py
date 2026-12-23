"""Time the fit and, when the metric exists, four batches of eight guided draws.

This excludes CMA-ES updates, Optuna storage and objective evaluations.
Run with the same BLAS and single-thread settings for each version.
"""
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


def benchmark(n, d, m):
    rng = np.random.default_rng(1337)
    sampler = JanusSampler(seed=42, n_startup_trials=0, gn_window=n)
    study = optuna.create_study(sampler=sampler)
    space = {f"x{i}": optuna.distributions.FloatDistribution(0, 1) for i in range(d)}
    sampler.sample_relative(study, study.ask(), space)
    opt = sampler.optimizer_dict[0]
    opt._signed = True
    opt._win_x = list(rng.uniform(size=(n, d)))
    opt._win_r = list(rng.standard_normal((n, m)))
    opt._win_f = list(np.sum(np.square(opt._win_r), axis=1))
    for i in range(12):
        start = perf_counter()
        step = opt._assemble_gn()
        batches = 4 if opt._geometry is not None else 0
        draws = [opt._cmix_candidate_samples(8) for _ in range(batches)]
        elapsed = perf_counter() - start
        assert np.isfinite(step).all() and np.isfinite(draws).all()
        if i:
            yield [janus_optuna.__version__, n, d, m, i, batches * 8, 1000 * elapsed]


if __name__ == "__main__":
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    print(janus_optuna.__file__, flush=True)
    with open(sys.argv[1], "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["version", "window", "parameters", "residuals", "repeat", "guided_draws", "ms"])
        for shape in [(80, 20, 20), (80, 100, 100), (80, 500, 50), (300, 1135, 111)]:
            rows = list(benchmark(*shape))
            writer.writerows(rows)
            print(shape, np.median([r[-1] for r in rows]), flush=True)
