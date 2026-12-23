"""Stagnation recovery for bounded continuous scalar search."""

import math

import numpy as np


class ScalarRecovery:
    """Keep a global incumbent while the host and its local model restart."""

    def __init__(self, low, high, population):
        self.low, self.width = low, high - low
        self.population = population
        self.patience = 20 + 2 * len(low)
        # Allow about 30 coordinate trials per variable after the last gain.
        self.probe_batches = math.ceil(30 * len(low) / population)
        self.best = self.run_best = self.run_middle = math.inf
        self.point = None
        self.stale = self.remaining = self.restarts = 0

    def observe(self, ranked):
        """Consume a scored batch sorted by loss. Return True for a new run."""
        point, score = ranked[0]
        improved = score < self.best
        if improved:
            self.point, self.best = point.copy(), score
        if self.remaining:
            if improved:
                self.remaining = self.probe_batches
            self.remaining -= 1
            return self.remaining == 0

        # One exceptional early point may take a steadily improving population
        # many generations to catch. Wait for both statistics to stall.
        middle = ranked[len(ranked) // 2][1]
        if score < self.run_best or middle < self.run_middle:
            self.stale = 0
            self.run_best = min(self.run_best, score)
            self.run_middle = min(self.run_middle, middle)
        else:
            self.stale += 1
        if self.stale >= self.patience and self.point is not None:
            self.before = self.best
            self.remaining = self.probe_batches
        return False

    def probes(self, rng):
        """Vary one coordinate per candidate, locally and across its range."""
        n = self.population
        batch = np.tile(self.point, (n, 1))
        axis = rng.integers(len(self.point), size=n)
        high = self.low + self.width
        batch[np.arange(n), axis] = rng.uniform(self.low[axis], high[axis])
        half = n // 2
        j = axis[:half]
        step = rng.uniform(-1, 1, size=half) * 10 ** rng.uniform(-3, -0.3, size=half)
        batch[np.arange(half), j] = np.clip(
            self.point[j] + step * self.width[j], self.low[j], high[j]
        )
        return batch

    def start(self, rng):
        """Polish a successful probe or explore from a fresh interior point."""
        self.restarts += 1
        self.stale = 0
        self.run_best = self.run_middle = math.inf
        if self.best < self.before:
            return self.point.copy(), 0.001 * self.width.min()
        mean = self.low + self.width * rng.uniform(0.1, 0.9, size=len(self.width))
        return mean, self.width.min() / 6
