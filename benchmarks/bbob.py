"""COCO BBOB bounded single-run study. Only scalar scores reach optimizers."""

import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import csv
import hashlib
import math
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cmaes
import numpy as np

import janus_optuna

DIMS = (5, 10, 20, 40)
BUDGETS = (20, 50, 100, 200, 500, 1000)
TARGETS = 10.0 ** np.linspace(2, -8, 51)
SUITE = None


class Done(Exception):
    pass


def optimize(name, d, seed, limit, fun):
    if name not in ("cma", "cma-restart"):
        assert name == janus_optuna.__version__
        janus_optuna.minimize(fun, [(-5.0, 5.0)] * d, max_evals=limit, seed=seed)
        return

    # Nominal JANUS initialization in [0,1], with the same bound clipping.
    def host(mean, rng_seed):
        return cmaes.CMA(
            mean=mean,
            sigma=1 / 6,
            seed=rng_seed,
            bounds=np.tile([0.0, 1.0], (d, 1)),
            n_max_resampling=0,
        )

    es = host(np.full(d, 0.5), seed)
    rng = np.random.default_rng(seed)
    best = middle = math.inf
    stale = 0
    for start in range(0, limit, es.population_size):
        X = np.asarray([es.ask() for _ in range(es.population_size)])[: limit - start]
        vals = [fun(x) for x in np.clip(-5.0 + 10.0 * X, -5.0, 5.0)]
        if start + len(X) < limit:
            es.tell(list(zip(X, vals)))
            if name == "cma-restart":
                # Same patience and fresh-start distribution as JANUS, without
                # coordinate probes. This control keeps the population size fixed.
                scores = sorted(vals)
                mid = scores[len(scores) // 2]
                stale = 0 if scores[0] < best or mid < middle else stale + 1
                best, middle = min(best, scores[0]), min(middle, mid)
                if stale >= 20 + 2 * d:
                    es = host(rng.uniform(0.1, 0.9, size=d), int(rng.integers(2**32)))
                    best = middle = math.inf
                    stale = 0


def case(spec):
    global SUITE
    name, d, fid, iid = spec
    if SUITE is None:
        import cocoex

        SUITE = cocoex.Suite("bbob", "instances: 91-150", "dimensions: 5,10,20,40")
    p = SUITE.get_problem_by_function_dimension_instance(fid, d, iid)
    assert p.evaluations == 0 and (p.id_function, p.dimension, p.id_instance) == (fid, d, iid)
    fopt = float(p._best_value)
    assert p.evaluations == 0
    seed = 10000000 * d + 100000 * fid + 100 * iid
    size = 4 + int(3 * math.log(d))
    limit = max(BUDGETS) * d
    losses = np.full(limit, np.inf)
    first = hashlib.sha256()
    i = 0

    def fun(x):
        nonlocal i
        if i < size:
            first.update(np.asarray(x, dtype="<f8").tobytes())
        value = float(p(x))
        losses[i] = value
        i += 1
        if p.final_target_hit:
            raise Done()
        return value

    with warnings.catch_warnings(record=True) as events:
        warnings.simplefilter("always", RuntimeWarning)
        try:
            optimize(name, d, seed, limit, fun)
        except Done:
            pass
    overflow = sum("overflow" in str(w.message) for w in events)
    runtime = sum(issubclass(w.category, RuntimeWarning) for w in events)
    assert i == p.evaluations and (i == limit or p.final_target_hit)
    assert np.isfinite(losses[:i]).all()
    best = np.maximum(0.0, np.minimum.accumulate(losses) - fopt)
    assert bool(best[-1] <= 1.0001e-8) == bool(p.final_target_hit) or abs(best[-1] - 1e-8) < 1.0e-10
    counts = np.searchsorted(-best, -TARGETS, side="left") + 1
    counts[-1] = i if p.final_target_hit else limit + 1
    p.free()
    row = dict(
        method=name,
        d=d,
        fid=fid,
        iid=iid,
        seed=seed,
        popsize=size,
        init=first.hexdigest(),
        overflows=overflow,
        runtime=runtime,
        calls=i,
        hit=(i if counts[-1] <= limit else ""),
    )
    for b in BUDGETS:
        row["gap" + str(b)] = best[d * b - 1]
        row["targets" + str(b)] = int((counts <= d * b).sum())
    return row


if __name__ == "__main__":
    import cocoex

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "method", nargs="?", default=janus_optuna.__version__,
        choices=("cma", "cma-restart", janus_optuna.__version__),
    )
    parser.add_argument("--first-instance", type=int, choices=(101, 111, 121), default=101)
    parser.add_argument(
        "--replicate",
        action="store_true",
        help="Use held-back instances 131-150 on f15-24 in 20D and 40D.",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("."))
    args = parser.parse_args()
    print(
        janus_optuna.__file__,
        janus_optuna.__version__,
        cmaes.__version__,
        cocoex.__version__,
        flush=True,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / (args.method + ".csv")
    if args.replicate:
        instances, dims, functions = range(131, 151), (20, 40), range(15, 25)
    else:
        instances = range(args.first_instance, args.first_instance + 10)
        dims, functions = DIMS, range(1, 25)
    cases = [(args.method, d, f, i) for i in instances for d in dims for f in functions]
    completed = set()
    if path.exists():
        with path.open() as f:
            for r in csv.DictReader(f):
                completed.add((r["method"], int(r["d"]), int(r["fid"]), int(r["iid"])))
    if not completed.issubset(cases):
        parser.error(
            "Existing results have a different instance range. Use a fresh output directory."
        )
    todo = [c for c in cases if c not in completed]
    start = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as ex, path.open("a", newline="") as f:
        for k, row in enumerate(ex.map(case, todo)):
            if not k:
                writer = csv.DictWriter(f, fieldnames=list(row))
                if not completed:
                    writer.writeheader()
            writer.writerow(row)
            if (k + 1) % 24 == 0 or k + 1 == len(todo):
                f.flush()
                print(
                    args.method, k + 1, len(todo), round(time.perf_counter() - start, 1), flush=True
                )
