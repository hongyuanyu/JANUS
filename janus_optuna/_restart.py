"""Stagnation recovery for bounded continuous scalar search."""

import math

import numpy as np


class ScalarRecovery:
    """Keep a global incumbent while the host and its local model restart."""

    # Defaults also cover a checkpoint saved mid-probe by 0.3.2.
    scout_point = None
    scout_score = math.inf

    def __init__(self, low, high, population):
        self.low, self.width = low, high - low
        self.population = population
        self.patience = 20 + 2 * len(low)
        # Allow about 30 trials per variable after the last gain.
        self.probe_batches = math.ceil(30 * len(low) / population)
        self.best = self.run_best = self.run_middle = math.inf
        self.point = None
        self.stale = self.remaining = self.restarts = 0

    @property
    def scouting(self):
        """Use the last quarter for joint exploration only if no probe helped."""
        return 0 < 4 * self.remaining <= self.probe_batches and self.best == self.before

    def observe(self, ranked):
        """Consume a scored batch sorted by loss. Return True for a new run."""
        point, score = ranked[0]
        if self.scouting and score < self.scout_score and math.isfinite(score):
            # A restart seed need not beat the incumbent. Never score it twice.
            self.scout_point, self.scout_score = point.copy(), score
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
            self.scout_point, self.scout_score = None, math.inf
            self.remaining = self.probe_batches
        return False

    def probes(self, rng):
        """Probe individual coordinates first, then sample across the box."""
        n = self.population
        if self.scouting:
            # A randomized Latin hypercube. Each column visits every stratum
            # exactly once, without assuming that the variables are separable.
            shape = (n, len(self.width))
            jitter = rng.random(shape)
            strata = rng.random(shape).argsort(axis=0)
            return self.low + self.width * ((strata + jitter) / n)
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
        """Polish an improvement or start from the best joint sample available."""
        self.restarts += 1
        self.stale = 0
        self.run_best = self.run_middle = math.inf
        if self.best < self.before:
            return self.point.copy(), 0.001 * self.width.min()
        # Draw the fallback independently of whether the joint scores were finite.
        mean = self.low + self.width * rng.uniform(0.1, 0.9, size=len(self.width))
        if self.scout_point is not None:
            mean = self.scout_point.copy()
        return mean, self.width.min() / 6
