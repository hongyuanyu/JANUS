"""Fit a 3x3 color correction matrix in batches of synthetic RGB predictions."""

import numpy as np

from janus_opt import minimize


def main():
    patches = np.random.default_rng(42).uniform(0.1, 0.9, (24, 3))
    target = patches @ np.array([
        [1.12, -0.07, -0.05],
        [-0.08, 1.19, -0.11],
        [0.03, -0.13, 1.10],
    ]).T

    def residuals(points):
        # One row per candidate. Keep the 72 channel errors in a fixed order.
        matrices = points.reshape(-1, 3, 3)
        predictions = patches @ matrices.transpose(0, 2, 1)
        return (predictions - target).reshape(len(points), -1)

    def progress(result):
        print(f"{result.nfev:3} evaluations, best squared error {result.fun:.3g}")

    bounds = [(0.6, 1.4) if i == j else (-0.4, 0.4) for i in range(3) for j in range(3)]
    result = minimize(
        residuals, bounds, x0=np.eye(3).ravel(), target=1e-10, max_evals=160,
        vectorized=True, callback=progress, seed=0,
    )
    print(result.stop_reason)
    print(result.x.reshape(3, 3))
    return result


if __name__ == "__main__":
    main()
