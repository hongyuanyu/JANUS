"""Compare installed JANUS versions with the public Optuna API and paired seeds.

Run once per installation: python benchmarks/compare_defaults.py output.csv
Use the same Optuna, cmaes and NumPy versions in both environments.
"""
import argparse
import csv
import hashlib
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import optuna

import janus_optuna
from janus_optuna import JanusSampler

PATCHES = np.random.default_rng(42).uniform(0.1, 0.9, (24, 3))
REFERENCE = PATCHES @ np.array([[1.12, -0.07, -0.05], [-0.08, 1.19, -0.11], [0.03, -0.13, 1.10]]).T
# Budget, threshold on unscaled error. No target or optimum is passed to the sampler.
TASKS = {
    "rgb": (260, 1e-5),
    "rgb_small": (260, 1e-5),
    "rgb_large": (260, 1e-5),
    "saturated": (260, 1e-5),
    "noisy": (260, 1e-4),
    "ellipsoid": (420, 1e-4),
    "rosenbrock": (650, 1e-2),
    "components": (240, 1e-3),
    "scalar": (350, 1e-4),
    "log": (250, 1e-3),
    "rotated": (700, 1e-2),
    "valley": (700, 1e-2),
    "multimodal": (500, 1.0),
    "underdetermined": (320, 1e-5),
}


def run(case):
    name, seed = case
    rng = np.random.default_rng(seed)
    budget, target = TASKS[name]
    scale = {"rgb_small": 0.001, "rgb_large": 1000.0}.get(name, 1.0)
    # Use a fixed rotation independent of the sampler seed.
    rotation, _ = np.linalg.qr(np.random.default_rng(123).normal(size=(10, 10)))
    scores = []
    first = hashlib.sha256()

    def objective(trial):
        if name == "underdetermined":
            x = np.array([trial.suggest_float(f"x{i}", -1.0, 1.0) for i in range(30)])
            r = x.reshape(3, 10).sum(axis=0) - np.linspace(-0.7, 0.7, 10)
        elif name in ("ellipsoid", "rosenbrock", "scalar", "rotated", "valley", "multimodal"):
            d = 20 if name == "ellipsoid" else 10
            x = np.array([trial.suggest_float(f"x{i}", -2.0, 2.0) for i in range(d)])
            if name in ("rosenbrock", "valley"):
                r = np.r_[10 * (x[1::2] - x[::2]**2), 1 - x[::2]]
            else:
                r = x - np.linspace(-0.8, 0.8, d)
                if name == "ellipsoid":
                    r *= np.geomspace(0.1, 10.0, d)
                elif name == "rotated":
                    r = (rotation @ r) * np.geomspace(0.1, 10.0, d)
                elif name == "multimodal":
                    r = np.r_[r, np.sqrt(20) * np.sin(np.pi * r)]
        elif name == "components":
            x = np.array([trial.suggest_float(f"x{i}", 0.0, 1.0) for i in range(10)])
            w = np.linspace(1.0, 5.0, 10)
            r = np.r_[np.sqrt(w) * (1 - x), x] / np.sqrt(10)
        elif name == "log":
            x = np.array([trial.suggest_float(f"x{i}", 1e-8, 1e2, log=True) for i in range(6)])
            r = np.log10(x) - np.linspace(-7, 1, len(x))
        else:
            x = np.array([trial.suggest_float(f"m{i}{j}", a - 0.4, a + 0.4)
                          for i in range(3) for j in range(3) for a in [float(i == j)]])
            pred = PATCHES @ x.reshape(3, 3).T
            if name == "saturated":
                r = (np.tanh(2 * pred) - np.tanh(2 * REFERENCE)).ravel()
            else:
                r = (pred - REFERENCE).ravel()
        if not scores:
            first.update(x.tobytes())
        actual = float(r @ r)
        if name == "components":
            actual = max(0.0, actual - float(np.mean(w / (1 + w))))
        scores.append(actual)
        # Fresh observation noise per evaluation. Score the true parameter error separately.
        if name == "noisy":
            r = r + rng.normal(0.0, 0.001, size=r.size)
        r *= scale
        if name == "components":
            trial.set_user_attr("component_losses", (r**2).tolist())
        elif name not in ("scalar", "rotated", "valley", "multimodal"):
            trial.set_user_attr("signed_residuals", r.tolist())
        return float(r @ r)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(sampler=JanusSampler(seed=seed))
    study.optimize(objective, n_trials=budget)
    hits = np.flatnonzero(np.array(scores) <= target)
    return dict(version=janus_optuna.__version__, task=name, seed=seed, first=first.hexdigest(),
                budget=budget, target=target, hit=int(hits[0] + 1) if len(hits) else "",
                best=min(scores))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--start", type=int, default=101)
    args = parser.parse_args()
    print(janus_optuna.__file__, flush=True)
    cases = [(name, seed) for name in TASKS for seed in range(args.start, args.start + args.seeds)]
    with ProcessPoolExecutor(args.workers) as pool, args.csv.open("w", newline="") as stream:
        for i, row in enumerate(pool.map(run, cases)):
            if i == 0:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            if (i + 1) % args.seeds == 0:
                stream.flush()
                print(row["task"], flush=True)
