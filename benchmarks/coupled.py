"""Independent synthetic stress test on 100-D rotated landscapes, all with minimum zero."""

import argparse
import csv
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from bbob import Done, optimize  # Sets single-threaded BLAS before importing NumPy.
import janus_optuna
import numpy as np

TASKS = ("periodic", "double", "basins")
DIM = 100
BUDGET = 500 * DIM


def landscape(task, seed):
    rng = np.random.default_rng(seed)
    rotation = np.linalg.qr(rng.normal(size=(DIM, DIM)))[0]
    optimum = rng.uniform(-2.0, 2.0, DIM)

    if task == "basins":
        centers = np.vstack((optimum, rng.uniform(-2.0, 2.0, (11, DIM)))) @ rotation
        weights = np.exp(rng.uniform(-1.0, 1.0, centers.shape))
        penalty = np.linspace(0.0, 1.0, len(centers))

        def loss(x):
            scores = np.mean(weights * (x @ rotation - centers) ** 2, axis=1)
            return (scores + penalty).min()

    elif task == "periodic":

        def loss(x):
            z = (x - optimum) @ rotation
            return np.mean(z**2 + 20 * np.sin(np.pi * z) ** 2)

    elif task == "double":

        def loss(x):
            z = (x - optimum) @ rotation
            return np.mean((z * (z + 2)) ** 2 + 0.02 * z**2)
    else:
        raise ValueError(task)
    assert loss(optimum) < 1.0e-18
    return loss


def case(spec):
    method, task, seed = spec
    loss = landscape(task, seed)
    trace = []
    initial = hashlib.sha256()

    def objective(x):
        assert np.isfinite(x).all() and np.all(np.abs(x) <= 5.0)
        if len(trace) < 4 + int(3 * np.log(DIM)):
            initial.update(np.asarray(x, dtype="<f8").tobytes())
        score = float(loss(x))
        assert np.isfinite(score)
        trace.append(score)
        if score <= 1e-8:
            raise Done()
        return score

    try:
        optimize(method, DIM, seed + 100000, BUDGET, objective)
    except Done:
        pass
    best = min(trace)
    assert len(trace) == BUDGET or best <= 1e-8
    return dict(
        method=method,
        task=task,
        seed=seed,
        initial=initial.hexdigest(),
        calls=len(trace),
        best100=min(trace[: 100 * DIM]),
        best500=best,
        hit=len(trace) if best <= 1e-8 else "",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", nargs="?", default=janus_optuna.__version__,
                        choices=("cma-restart", janus_optuna.__version__))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, default=Path("."))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    tasks = [(args.method, task, seed) for seed in range(5301, 5311) for task in TASKS]
    path = args.output / ("coupled-" + args.method + ".csv")
    with ProcessPoolExecutor(args.workers) as pool, path.open("w", newline="") as out:
        for i, row in enumerate(pool.map(case, tasks)):
            if not i:
                writer = csv.DictWriter(out, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            out.flush()
            print(i + 1, len(tasks), flush=True)
