"""Reproduce the README comparison on a 10-D regularized least-squares problem.

Run from the repository root after installing the examples extra:
    python -m examples.convergence

Each coordinate contributes w*(1-x)^2 + x^2, for x in [0, 1]. Completing
the square gives (1+w)*(x-w/(1+w))^2 + w/(1+w). The analytic minimum is
only used to score the traces, never to generate or select candidates.
"""

import csv
from pathlib import Path

import numpy as np
import optuna
from matplotlib import font_manager
from matplotlib.animation import PillowWriter
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from janus_optuna import JanusSampler


WEIGHTS = np.linspace(1.0, 5.0, 10)
SEEDS = range(21)
BUDGET = 400
TARGET = 1e-3
STARTUP = 10
METHODS = ("JANUS", "CMA-ES baseline")
COLORS = ("#FFC36B", "#46E1CB")
BG, TEXT, MUTED = "#091B2C", "#F6FAFE", "#A9BFD2"


def objective(trial: optuna.Trial, weights=WEIGHTS) -> float:
    x = np.array([trial.suggest_float(f"x{i}", 0.0, 1.0) for i in range(len(weights))])
    losses = np.concatenate([weights * (1 - x) ** 2, x ** 2])
    trial.set_user_attr("component_losses", losses.tolist())
    return float(losses.sum() / len(x))


def run(seed: int, *, baseline: bool, weights=WEIGHTS, budget=BUDGET, startup=STARTUP):
    # Use one CMA-ES implementation for both arms. Delaying the first fit
    # past the budget disables both types of JANUS candidate replacement.
    options = dict(gn_window=budget + 1, fuse_start=budget + 1) if baseline else {}
    sampler = JanusSampler(seed=seed, n_startup_trials=startup, **options)
    study = optuna.create_study(sampler=sampler, direction="minimize")
    study.optimize(lambda trial: objective(trial, weights), n_trials=budget)
    optimizer = sampler.optimizer_dict[0]
    if baseline and (optimizer._n_injected or optimizer._n_cmix):
        raise RuntimeError("Unexpected candidate injection in the CMA-ES baseline")
    if not baseline and not optimizer._n_injected:
        raise RuntimeError("JANUS generated no Gauss-Newton candidates")
    trials = study.get_trials(deepcopy=False)
    points = np.array([[t.params[f"x{i}"] for i in range(len(weights))] for t in trials])
    # Completing the square avoids subtracting nearly equal objective values
    # when the best trial is already at the optimum.
    error = points - weights / (1 + weights)
    gaps = np.mean((1 + weights) * error**2, axis=1)
    return np.minimum.accumulate(gaps), points


def benchmark():
    """Collect all best-so-far gaps and the first seed's search coordinates."""
    pairs = []
    for seed in SEEDS:
        janus, x = run(seed, baseline=False)
        baseline, y = run(seed, baseline=True)
        np.testing.assert_array_equal(x[:STARTUP], y[:STARTUP])
        if seed == SEEDS[0]:
            projection = np.stack([x, y])[:, :, [0, -1]]
        pairs.append([janus, baseline])
    return np.asarray(pairs), projection


def draw(fig, positions, curves, count):
    """Show a paired run in the first and last coordinates, scored in all ten."""
    fig.clear()
    fonts = font_manager.get_font_names()
    sans = "Segoe UI" if "Segoe UI" in fonts else "DejaVu Sans"
    mono = "Consolas" if "Consolas" in fonts else "DejaVu Sans Mono"

    def label(x, y, text, size, color=TEXT, *, bold=False, right=False):
        fig.text(x, y, text, color=color, fontsize=size, family=mono if right else sans,
                 weight="bold" if bold else "normal", ha="right" if right else "left")

    label(.052, .775, "JANUS", 55, bold=True)
    label(.055, .635, "Online Jacobian-Aligned Infill", 21)
    label(.055, .54, "for Black-Box Optimization", 21)
    for end, color, lw in [(.394, "#27465B", 1), (.117, COLORS[0], 2)]:
        fig.add_artist(Line2D([.055, end], [.452, .452], color=color, lw=lw))

    label(.055, .365, "Method", 13, MUTED)
    label(.231, .365, "Best gap", 13, MUTED)
    label(.309, .365, "Trials to 10⁻³", 13, MUTED)
    label(.505, .875, "10-D regularized least squares", 16, bold=True)
    label(.953, .875, f"{count:3d} / {BUDGET} trials", 12, COLORS[0], right=True)

    ax = fig.add_axes([.505, .167, .448, .61], facecolor=BG)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(color="#203A4F", lw=.72)
    ax.tick_params(length=0, colors=MUTED, labelsize=10, pad=8)
    ax.set_xlabel("Parameter 1", color=TEXT, labelpad=7, fontsize=11)
    ax.set_ylabel("Parameter 10", color=TEXT, labelpad=10, fontsize=11)

    # Zoom the shared viewport, without changing any candidate coordinates.
    optimum = (WEIGHTS / (1 + WEIGHTS))[[0, -1]]
    progress = np.clip((count - 40) / 350, 0, 1)
    span = 10 ** (-progress ** 2 * (3 - 2 * progress))
    center = np.clip(optimum, span / 2, 1 - span / 2)
    ticks = center[:, None] + span * np.linspace(-.5, .5, 5)
    ax.set_xticks(ticks[0])
    ax.set_yticks(ticks[1])
    ax.xaxis.set_major_formatter("{x:.3f}")
    ax.yaxis.set_major_formatter("{x:.3f}")
    ax.set_xlim(ticks[0, [0, -1]])
    ax.set_ylim(ticks[1, [0, -1]])
    ax.axvline(optimum[0], ls=(0, (4, 4)), lw=1, color=MUTED)
    ax.axhline(optimum[1], ls=(0, (4, 4)), lw=1, color=MUTED)
    ax.text(.02, .92, f"Zoom {1 / span:.1f}×", transform=ax.transAxes, color=TEXT,
            family=mono, fontsize=11, bbox=dict(facecolor=BG, alpha=.85, lw=0))

    for i in (1, 0):
        color, y = COLORS[i], .244 - i * .107
        gaps = curves[i, :count]
        hit = np.count_nonzero(gaps > TARGET) + 1
        label(.055, y, METHODS[i], 15, color, bold=True)
        label(.285, y, f"{gaps[-1]:.1e}", 14, color, right=True)
        label(.394, y, str(hit) if hit <= count else f">{count}", 16, color,
              right=True, bold=True)

        points = positions[i, :count]
        ax.scatter(*points[:-10].T, s=18, color=color, alpha=.30, lw=0)
        ax.scatter(*points[-10:].T, s=29, color=color, edgecolors=BG, lw=.5, zorder=3)
        # The first occurrence of the running minimum is the incumbent trial.
        best = points[np.argmin(gaps)]
        size = 260 if i and np.array_equal(gaps, curves[0, :count]) else 150
        ax.scatter(*best, s=420, color=color, alpha=.20, lw=0, zorder=4)
        ax.scatter(*best, s=size, color=color, edgecolors=BG, lw=1.3, zorder=5)


def main():
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    curves, positions = benchmark()
    # A miss sorts after every observed hit, without dropping that run.
    hits = (curves > TARGET).sum(axis=2) + 1
    for method, times in zip(METHODS, hits.T):
        successes = (times <= BUDGET).sum()
        median = int(np.median(times))
        result = str(median) if median <= BUDGET else f">{BUDGET}"
        print(f"{method}: {successes}/{len(SEEDS)} reached {TARGET}, median {result} trials")

    output = Path("assets/janus.gif")
    output.parent.mkdir(exist_ok=True)
    with output.with_name("janus-seeds.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["seed", "janus_first_hit", "cmaes_first_hit"])
        for seed, pair in zip(SEEDS, hits):
            writer.writerow([seed, *(n if n <= BUDGET else None for n in pair)])
    fig = Figure(figsize=(12, 4.35), dpi=100, facecolor=BG)
    FigureCanvasAgg(fig)
    writer = PillowWriter(fps=12)
    with writer.saving(fig, str(output), dpi=fig.dpi):
        # A complete first frame also works as a still preview.
        for count in [BUDGET, *range(5, BUDGET + 1, 5)]:
            draw(fig, positions, curves[0], count)
            for _ in range(12 if count == BUDGET else 1):
                writer.grab_frame(facecolor=BG)
    print(f"Saved {output} (seed {SEEDS[0]}, first hits {hits[0].tolist()})")


if __name__ == "__main__":
    main()
