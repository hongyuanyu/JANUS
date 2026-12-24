"""Run from the repository root. See README for budgets and solver settings."""
import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import json
import platform
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path

# Resolve the same JANUS source tree as the benchmark, including in worker processes.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cmaes
import dfols
import numpy as np
import optuna
from optuna.distributions import FloatDistribution
from scipy import optimize, sparse
from janus_optuna import JanusSampler
from cases import NIST, nist, verify, vision

COMMON = ("JANUS", "CMA-ES", "DE", "Nelder-Mead", "L-BFGS-B", "TRF", "DFO-LS")
RANDOM = {"JANUS", "CMA-ES", "DE", "TPE", "DFO-LS"}
SEEDS = range(10)
optuna.logging.set_verbosity(optuna.logging.ERROR)


class Limit(Exception):
    pass


class Meter:
    """Count real evaluations including numerical differentiation, logging all records."""

    def __init__(self, task, budget):
        self.task, self.budget, self.n, self.invalid = task, budget, 0, 0
        self.records = []
        self.initial = self._call(task.x0)
        self.first = True

    def _call(self, x):
        if self.n >= self.budget:
            raise Limit
        if not np.all(np.isfinite(x) & (x >= -1e-10) & (x <= 1+1e-10)):
            raise ValueError("Out of bounds")
        self.n += 1
        z = np.clip(x, 0., 1.)
        r = self.task.residual(z)
        if not np.isfinite(r).all():
            self.invalid += 1
            r = np.full_like(r, 1.e30)
        value = float(r @ r)
        if not self.records or value < self.records[-1][1]:
            self.records.append((self.n, value, z.tolist()))
        return r

    def vector(self, x):
        # x0 is charged once to every solver. Share only the first matching call.
        if self.first:
            self.first = False
            if np.array_equal(x, self.task.x0):
                return self.initial.copy()
        return self._call(x)

    def score(self, x):
        r = self.vector(x)
        return float(r @ r)


def janus(m, seed):
    # Same population loop as minimize(), with the official start supplied via
    # JanusSampler.x0 and one charged observation in the window.
    x0, d = m.task.x0, m.task.d
    sampler = JanusSampler(x0=dict(enumerate(x0)), seed=seed)
    space = {i: FloatDistribution(0., 1.) for i in range(d)}
    opt = sampler._new_optimizer(space, [], optuna.study.StudyDirection.MINIMIZE)
    assert np.allclose(opt._hi_np, 1.) and np.allclose(opt._es.mean, x0)
    r = m.vector(x0)
    opt._record(x0.copy(), float(r @ r), r, True)
    while m.n < m.budget:
        opt._generate()
        for i in range(opt._popsize):
            if i and opt._projection is not None:
                opt._refine(i)
            point = opt._pending_xs[i]
            r = m.vector(point)
            score = float(r @ r)
            opt._unbatched[m.n] = (point, score)
            opt._record(point, score, r, True)
            if m.n == m.budget:
                return
        opt._update_es()


def solve(method, m, seed):
    x0, d, budget = m.task.x0.copy(), m.task.d, m.budget
    bounds = [(0., 1.)] * d
    if method == "JANUS":
        janus(m, seed)
    elif method == "CMA-ES":
        es = cmaes.CMA(mean=x0, sigma=1/6, bounds=np.array(bounds), seed=seed)
        while m.n < budget:
            solutions = []
            for _ in range(es.population_size):
                x = es.ask()
                solutions.append((x, m.score(x)))
                if m.n == budget:
                    return
            es.tell(solutions)
    elif method == "DE":
        result = optimize.differential_evolution(m.score, bounds, x0=x0, seed=seed,
                                                 maxiter=budget, polish=False)
        return result.message
    elif method in ("Nelder-Mead", "L-BFGS-B"):
        opts = {"maxfev": budget} if method == "Nelder-Mead" else {"maxfun": budget}
        result = optimize.minimize(m.score, x0, method=method, bounds=bounds, options=opts)
        return result.message
    elif method in ("TRF", "TRF-sparse"):
        pattern = None
        if method == "TRF-sparse":
            # Each training residual depends only on its own camera.
            pattern = sparse.kron(sparse.eye(d // 9), np.ones((128, 9)), format="csr")
        result = optimize.least_squares(m.vector, x0, bounds=(0., 1.), method="trf",
                                        jac="2-point", max_nfev=budget, jac_sparsity=pattern)
        return result.message
    elif method == "DFO-LS":
        np.random.seed(seed)
        result = dfols.solve(m.vector, x0, bounds=(np.zeros(d), np.ones(d)),
                             maxfun=budget, do_logging=False)
        return result.msg
    elif method == "TPE":
        sampler = optuna.samplers.TPESampler(seed=seed)
        study = optuna.create_study(sampler=sampler, direction="minimize")
        study.enqueue_trial({str(i): float(x0[i]) for i in range(d)})

        def objective(trial):
            return m.score(np.array([trial.suggest_float(str(i), 0., 1.) for i in range(d)]))

        study.optimize(objective, n_trials=budget)
    else:
        raise KeyError(method)


def run(job):
    folder, name, start, method, seed = job
    task = vision(folder, start) if name == "BAL" else nist(folder, name, start)
    budget = (50 if name == "BAL" else 100) * task.d
    t0 = time.perf_counter()
    meter = Meter(task, budget)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("once")
        try:
            message = solve(method, meter, seed)
        except Limit:
            message = "budget"
    elapsed = time.perf_counter() - t0
    z = np.array(meter.records[-1][2])
    loss = meter.records[-1][1]
    assert 1 <= meter.n <= budget
    # Independent post-run validation is excluded from the search budget.
    r = task.residual(z)
    np.testing.assert_allclose(r @ r, loss, rtol=1e-11, atol=1e-14)
    if task.test:
        before, after = task.test(task.x0), task.test(z)
        held = len(before) // 2
        test0 = np.linalg.norm(before) / np.sqrt(held)
        test1 = np.linalg.norm(after) / np.sqrt(held)
    else:
        held, test0, test1 = 0, None, None
    return dict(problem=name, start=start, method=method, seed=seed, d=task.d,
                outputs=len(r), budget=budget, calls=meter.n, invalid=meter.invalid,
                seconds=elapsed, initial=meter.records[0][1], best=loss, reference=task.reference,
                test_n=held, test_initial=test0, test_best=test1,
                status="budget" if meter.n == budget else str(message),
                warnings=" | ".join(sorted(set(str(w.message) for w in caught))),
                records=meter.records)


def jobs(folder, suite):
    if suite == "nist":
        for name in NIST:
            for start in (1, 2):
                for method in (*COMMON, "TPE"):
                    for seed in SEEDS if method in RANDOM else [0]:
                        yield str(folder), name, start, method, seed
    else:
        for group in (0, 1, 2, 3, 4):
            for method in (*COMMON, "TRF-sparse"):
                for seed in SEEDS if method in RANDOM else [0]:
                    yield str(folder), "BAL", group, method, seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--output", type=Path, default=Path("runs"))
    ap.add_argument("--suite", choices=["nist", "bal", "all"], default="all")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--methods", nargs="+")
    ap.add_argument("--fetch", action="store_true")
    args = ap.parse_args()
    verify(args.data, args.fetch)
    args.output.mkdir(parents=True, exist_ok=True)
    modules = ["numpy", "scipy", "optuna", "cmaes", "DFO-LS", "pandas", "matplotlib"]
    env = {name: version(name) for name in modules}
    env.update(python=platform.python_version(), system=platform.system())
    (args.output / "environment.json").write_text(json.dumps(env, indent=2))
    runs = []
    for suite in (["nist", "bal"] if args.suite == "all" else [args.suite]):
        for job in jobs(args.data, suite):
            if args.methods and job[3] not in args.methods:
                continue
            filename = "_".join(map(str, job[1:])) + ".json"
            path = args.output / filename
            if path.exists():
                saved = json.loads(path.read_text(encoding="utf8"))
                if saved["budget"] != (50 if job[1] == "BAL" else 100) * saved["d"]:
                    raise ValueError(f"Different budget in {path}. Choose a fresh --output directory.")
                continue
            runs.append((job, path))
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(run, job): path for job, path in runs}
        for i, f in enumerate(as_completed(futures), 1):
            path = futures[f]
            row = f.result()
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(row, allow_nan=False), encoding="utf8")
            tmp.replace(path)
            if i % 50 == 0 or i == len(futures):
                print(i, "/", len(futures), path.name, flush=True)


if __name__ == "__main__":
    main()
