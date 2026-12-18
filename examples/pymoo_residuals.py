"""Fit one RGB calibration under two illuminants with pymoo's SMS-EMOA.

Run python -m examples.pymoo_residuals after pip install ".[pymoo]".
The two MSEs drive survival. JANUS fits the signed residuals from the same
evaluations before proposing one of the next generation's offspring.
"""

import argparse
import csv
from collections import deque
from pathlib import Path

import numpy as np
from pymoo.algorithms.moo.sms import SMSEMOA
from pymoo.core.problem import Problem
from pymoo.indicators.hv import HV

from janus_optuna.janus_moo_cmix import _fit_residual_jacobian, _inverse_metric_cov


class ColorCalibration(Problem):
    """Synthetic RGB patches viewed under warm and cool lighting."""

    def __init__(self):
        super().__init__(n_var=4, n_obj=2, xl=0.0, xu=1.0)
        self.target = np.random.default_rng(42).uniform(0.1, 0.8, (24, 3))
        lights = np.array([[1.15, 1.0, 0.85], [0.9, 1.0, 1.1]])
        self.images = self.target * lights[:, None, :]

    def _evaluate(self, x, out, **kwargs):
        gains = 0.7 + 0.6 * x[:, None, None, :3]
        offset = 0.1 * (x[:, None, None, 3:] - 0.5)
        errors = self.images * gains + offset - self.target
        out["F"] = (errors**2).mean(axis=(2, 3))
        out["signed_residuals"] = errors.reshape(len(x), -1)


def propose(history, front, rng, weight=None):
    # This problem already uses the unit cube for all four parameters.
    x, residuals = (np.vstack(blocks) for blocks in zip(*history))
    if weight is not None:
        # Each half contains the same number of observations. Scaling by sqrt(w)
        # gives a weighted sum of squared errors for the two illuminants.
        residuals = residuals * np.repeat(np.sqrt([weight, 1 - weight]), residuals.shape[1] // 2)
    jac = _fit_residual_jacobian(x, residuals, ridge=0.01)
    if jac is None:
        return None
    metric = jac.T @ jac
    if weight is not None:
        # Experimental weighted Gauss-Newton step for grouped least squares.
        best = np.argmin((residuals**2).sum(axis=1))
        step = np.linalg.solve(metric + 0.01 * np.eye(x.shape[1]), jac.T @ residuals[best])
        return np.clip(x[best] - step, 0.0, 1.0)
    cov = _inverse_metric_cov(metric, damping=0.01, sigma=0.025)
    if cov is None:
        return None
    center = front[rng.integers(len(front))]
    return np.clip(rng.multivariate_normal(center, cov), 0.0, 1.0)


STRATEGIES = ("baseline", "metric", "direction")


def run(seed=0, generations=12, *, strategy="direction"):
    if strategy not in STRATEGIES:
        raise ValueError("Choose baseline, metric or direction.")
    problem = ColorCalibration()
    algorithm = SMSEMOA(pop_size=24, n_offsprings=24)
    algorithm.setup(problem, termination=("n_gen", generations), seed=seed)
    history = deque(maxlen=3)
    weights = iter(np.linspace(0, 1, max(0, generations - history.maxlen)))
    replaced = 0
    while algorithm.has_next():
        batch = algorithm.ask()
        if strategy != "baseline" and len(history) == history.maxlen:
            weight = next(weights) if strategy == "direction" else None
            point = propose(history, algorithm.opt.get("X"), algorithm.random_state, weight)
            if point is not None:
                known = np.vstack((algorithm.pop.get("X"), batch.get("X")))
                if np.linalg.norm(known - point, axis=1).min() > 1e-12:
                    batch[-1].set("X", point)
                    replaced += 1
        algorithm.evaluator.eval(problem, batch)
        if strategy != "baseline":
            residuals = batch.get("signed_residuals")
            if residuals.ndim != 2 or not np.isfinite(residuals).all():
                raise ValueError("Expected signed residuals for each evaluated design.")
            history.append((batch.get("X"), residuals))
        algorithm.tell(infills=batch)
    return algorithm, replaced


def compare(seed):
    hv = HV(ref_point=np.array([0.02, 0.02]))
    row = {"seed": seed}
    for strategy in STRATEGIES:
        algorithm, replaced = run(seed, strategy=strategy)
        front = algorithm.opt.get("F")
        row[f"{strategy}_evaluations"] = algorithm.evaluator.n_eval
        row[f"{strategy}_replacements"] = replaced
        row[f"{strategy}_hv_0.02_0.02"] = hv(front)
        row[f"{strategy}_best_mean_mse"] = front.mean(axis=1).min()
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if args.start_seed < 0 or args.runs < 1:
        parser.error("Use a nonnegative starting seed and a positive run count.")
    rows = [compare(seed) for seed in range(args.start_seed, args.start_seed + args.runs)]
    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    baseline = np.array([r["baseline_hv_0.02_0.02"] for r in rows])
    print(f"SMS-EMOA, {len(rows)} runs, median hypervolume {np.median(baseline):.8f}")
    for strategy in STRATEGIES[1:]:
        hv = np.array([r[f"{strategy}_hv_0.02_0.02"] for r in rows])
        delta = 100 * (hv / baseline - 1)
        print(
            f"{strategy}: {sum(delta > 0)}/{len(rows)} wins, median change {np.median(delta):+.2f}%"
        )


if __name__ == "__main__":
    main()
