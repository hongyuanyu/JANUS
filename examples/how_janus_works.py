"""Render the live single-objective JANUS example in the README.

Run python -m examples.how_janus_works from the project root. The plots use
the first 21 generations of the JANUS arm of examples.search_3d.
"""

from dataclasses import dataclass
import logging
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import optuna
import torch
from matplotlib.colors import LinearSegmentedColormap, Normalize, SymLogNorm
from matplotlib.patches import Circle, FancyBboxPatch

from janus_optuna import JanusSampler
from janus_optuna.janus import _standardize

if __package__:
    from .convergence import objective, TARGET
    from .search_3d import COLORS, GRID, INK, MUTED, POPULATION, SEED, SHARED, WEIGHTS, save_animation
else:
    from convergence import objective, TARGET
    from search_3d import COLORS, GRID, INK, MUTED, POPULATION, SEED, SHARED, WEIGHTS, save_animation


WIDTH, HEIGHT = 1520, 750
LAST = 21
REFINE, EXPLORE, HOST = COLORS[0], SHARED, COLORS[1]
HISTORY = LinearSegmentedColormap.from_list("residuals", ["#EEF4FF", "#76ABED", "#2444A5"])
HISTORY.set_bad("#F2F5FB")
SENSITIVITY = LinearSegmentedColormap.from_list("sensitivity", [EXPLORE, "#F1F4FC", REFINE])


@dataclass
class Batch:
    generation: int
    jacobian: np.ndarray
    fit_size: int
    refined: int
    explored: int

    @property
    def sources(self):
        native = POPULATION - self.refined - self.explored
        # The sampler inserts the bounded step first and metric samples last.
        return [REFINE] * self.refined + [HOST] * native + [EXPLORE] * self.explored


def fitted_jacobian(optimizer):
    """Recover the displayed J from the exact regression window and check it."""
    z, _, sd = _standardize(np.asarray(optimizer._win_x))
    s = np.sqrt(optimizer._win_r)
    normal = z.T @ z + optimizer._gn_ridge * np.eye(z.shape[1])
    jac = (np.linalg.solve(normal, z.T) @ (s - s.mean(0))).T / sd
    np.testing.assert_allclose(jac.T @ jac, optimizer._last_JtJ, atol=1e-10)
    # CMA-ES sorts labels lexically. Show columns in numeric parameter order.
    order = [optimizer._param_names.index(f"x{i}") for i in range(len(WEIGHTS))]
    return jac[:, order]


def replay():
    """Read counters after the first trial of a batch, without changing proposals."""
    sampler = JanusSampler(seed=SEED, n_startup_trials=POPULATION)
    study = optuna.create_study(sampler=sampler)
    batches = []
    injected = mixed = 0

    def observe(study, trial):
        nonlocal injected, mixed
        if trial.number % POPULATION or not sampler.optimizer_dict:
            return
        opt = sampler.optimizer_dict[0]
        nr, ne = opt._n_injected - injected, opt._n_cmix - mixed
        injected, mixed = opt._n_injected, opt._n_cmix
        if not injected:
            return
        if nr:
            jac, size = fitted_jacobian(opt), len(opt._win_x)
        else:
            jac, size = batches[-1].jacobian, batches[-1].fit_size
        batches.append(Batch(trial.number // POPULATION + 1, jac, size, nr, ne))

    study.optimize(lambda trial: objective(trial, WEIGHTS), n_trials=LAST * POPULATION,
                   callbacks=[observe])
    trials = study.get_trials(deepcopy=False)
    residuals = np.sqrt([t.user_attrs["component_losses"] for t in trials])
    gap = np.array([t.value for t in trials]) - (WEIGHTS / (1 + WEIGHTS)).mean()
    if not batches:
        raise RuntimeError("No Jacobian fit within the replay")
    return batches, residuals, gap


def timeline(batches):
    """Slow down refits and give the viewer time to see the first score after each fit."""
    yield (len(batches) - 1, "update", 1.), 1200
    for i, batch in enumerate(batches):
        if batch.refined:
            for t in np.linspace(0, 1, 15):
                yield (i, "fit", t), 340 if t == 1 else 80
        for t in np.linspace(0, 1, 19 if batch.refined else 13):
            yield (i, "propose", t), 240 if t == 1 else 60
        for n in range(1, POPULATION + 1):
            delay = 90 if batch.refined else 70
            if batch.refined and n == 1:
                delay = 700
            yield (i, "evaluate", n), delay
        for t in np.linspace(0, 1, 23 if batch.refined else 17):
            yield (i, "update", t), 300 if t == 1 else 40


def flow(ax, points, phase, color, *, merged=False):
    """Advance a pulse by arc length so it moves evenly through the bends."""
    line = np.array(points, dtype=float)
    ax.plot(*line.T, color="#C7D1E3", lw=1.5, zorder=0)
    if 0 <= phase <= 1:
        distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        tip = phase * distance[-1]
        x, y = [np.interp(tip, distance, v) for v in line.T]
        trail = np.vstack([line[distance < tip], [x, y]])
        ax.plot(*trail.T, color=color, lw=2, zorder=1)
        ax.scatter(x, y, s=285, color=color, alpha=.15, lw=0, zorder=3)
        ax.plot(x, y, "o", ms=9, color=color, mec="white", mew=1.3, zorder=4)
    ax.annotate("", line[-1], line[-2],
                arrowprops=dict(arrowstyle="-|>", color=INK if merged else color, lw=0,
                                mutation_scale=16))


def route(x0, y0, x1, y1):
    """Smooth, horizontal joins on both ends of a branch."""
    t = np.linspace(0, 1, 48)
    return np.column_stack([x0 + (x1 - x0) * (t + .34 * np.sin(2 * np.pi * t) / np.pi),
                            y0 + (y1 - y0) * t * t * (3 - 2 * t)])


def label(ax, x, y, text, size=13, color=INK, bold=False, ha="center"):
    ax.text(x, y, text, fontsize=size, color=color, weight="bold" if bold else "normal",
            ha=ha, va="center", zorder=5)


def header(ax, batches, current):
    # The small converging paths echo the two search mechanisms.
    for y, color in [(704, REFINE), (668, EXPLORE)]:
        ax.plot([50, 66, 84, 98], [y, y, 686, 686], lw=3.5, color=color,
                solid_capstyle="round", solid_joinstyle="round")
        ax.plot(50, y, "o", ms=7, color=color)
    ax.plot(98, 686, "o", ms=9, color=INK, mec="white", mew=1.5)
    label(ax, 121, 686, "How JANUS works", 25, bold=True, ha="left")
    label(ax, 855, 686, "Generation", 15, MUTED, ha="right")
    xs = np.linspace(905, 1448, len(batches))
    ax.plot([xs[0], xs[-1]], [686, 686], lw=1.2, color=GRID)
    for i, (x, b) in enumerate(zip(xs, batches)):
        active = i == current
        fill = SHARED if active else ("#E9EDFF" if i < current else "#F3F5F9")
        ax.add_patch(Circle((x, 686), 23 if active else 20, fc=fill, ec="white", lw=2, zorder=3))
        label(ax, x, 686, b.generation, 13, "white" if active else MUTED, active)
    ax.plot([45, WIDTH - 45], [628, 628], color=GRID, lw=1)


def heatmap(ax, x, data, cmap, norm):
    # Tile groups of residuals so the matrices stay legible at README width.
    rows, cols = data.shape
    ax.pcolormesh(np.linspace(x, x + 208, cols + 1), np.linspace(521, 265, rows + 1),
                  data, cmap=cmap, norm=norm, edgecolors="white", linewidth=.55)


def matrices(ax, residuals, batch, recorded, stage, step):
    label(ax, 153, 578, "Residual history", 16, bold=True)
    label(ax, 454, 578, "Jacobian", 16, bold=True)
    # A history tile averages one generation and ten residual components.
    count = recorded // POPULATION
    grouped = residuals.reshape(LAST, POPULATION, -1, 10).mean(axis=(1, 3))
    history = np.ma.masked_where(np.broadcast_to(np.arange(LAST)[:, None] >= count, grouped.shape),
                                 grouped)
    heatmap(ax, 49, history, HISTORY, Normalize(.30, 1.15))
    front = 521 - 256 * count / LAST
    ax.plot([49, 257], [front, front], color=SHARED, lw=1.5)
    # Each sensitivity tile is a signed mean over a 10-by-10 block of J.
    jac = batch.jacobian.reshape(20, 10, 10, 10).mean(axis=(1, 3))
    heatmap(ax, 350, jac, SENSITIVITY, SymLogNorm(.0001, vmin=-.25, vmax=.25))
    fitting = stage == "fit"
    if fitting:
        line = 521 - 256 * step
        ax.fill_between([350, 558], 265, line, color="white", alpha=.88)
        ax.plot([350, 558], [line, line], color=SHARED, lw=2.4)
    label(ax, 153, 226, f"{recorded} trials", 15, bold=True)
    label(ax, 153, 194, "200 residuals per trial", 12, MUTED)
    label(ax, 454, 226, "200 × 100", 15, bold=True)
    label(ax, 454, 194, f"Fit on {batch.fit_size} trials", 12, MUTED)
    flow(ax, [(264, 393), (341, 393)], step if fitting else -1, SHARED)


def population(ax, batch, stage, step, done, next_fit):
    label(ax, 809, 578, f"{POPULATION} candidates", 16, bold=True)
    sources = batch.sources
    groups = [(481, REFINE, "Gauss–Newton", "s"),
              (364, EXPLORE, "Inverse curvature", "o"),
              (247, HOST, "CMA-ES", "o")]
    phase = step if stage == "propose" else -1
    for y, color, name, marker in groups:
        slots = [i for i, source in enumerate(sources) if source == color]
        tone = color if slots else MUTED
        if color != HOST and slots:
            flow(ax, route(567, 393, 643, y), phase * 2, color)
        ax.add_patch(FancyBboxPatch((651, y - 47), 316, 94, boxstyle="round,pad=0,rounding_size=14",
                                    fc=tone, alpha=.065, ec="none"))
        label(ax, 668, y + 19, name, 14, tone, True, ha="left")
        label(ax, 949, y + 19, len(slots), 15, tone, True, ha="right")
        if color == REFINE and not slots and next_fit:
            label(ax, 668, y - 17, f"Next fit in generation {next_fit}", 12, MUTED, ha="left")
        for j, trial in enumerate(slots):
            x = 678 + j * 29
            if stage == "fit" or (stage == "propose" and phase < .2 + .32 * (j + 1) / len(slots)):
                ax.plot(x, y - 17, marker, ms=9, mfc="white", mec="#CCD5E4")
                continue
            if stage == "evaluate" and trial == done - 1:
                ax.plot(x, y - 17, marker, ms=17, mec=color, mfc="white", mew=1.3)
            ax.plot(x, y - 17, marker, ms=9, mec=color, mew=1.5,
                    mfc=color if trial < done else "white")
        if slots:
            flow(ax, route(973, y, 1047, 393), phase * 2 - 1, color, merged=True)


def scores(fig, batches, gaps, count, evaluating):
    chart = fig.add_axes([1110 / WIDTH, 250 / HEIGHT, 362 / WIDTH, 271 / HEIGHT])
    origin = (batches[0].generation - 2) * POPULATION
    chart.set(yscale="log", xlim=(origin - 2, len(gaps) + 3), ylim=(2e-5, 1.3))
    chart.set_xticks([(b.generation - 1) * POPULATION + 1 for b in batches if b.refined])
    chart.set_yticks([1, 1e-2, 1e-4])
    chart.minorticks_off()
    chart.set_axisbelow(True)
    chart.grid(axis="y", lw=.8, color=GRID)
    chart.spines[:].set_visible(False)
    chart.tick_params(length=0, colors=MUTED, labelsize=12, pad=6)
    chart.set_xlabel("Evaluations", fontsize=13, color=MUTED, labelpad=8)
    chart.axhspan(2e-5, TARGET, color="#EFF9F7", zorder=0)
    chart.axhline(TARGET, color=HOST, ls=(0, (4, 3)), lw=1)
    chart.text(origin + 3, TARGET / 2.5, "Target ≤ 10⁻³", color=HOST, size=12)
    sources = np.array([HOST] * POPULATION + [c for b in batches for c in b.sources])
    x = np.arange(origin + 1, count + 1)
    chart.step(x, np.minimum.accumulate(gaps[:count])[origin:], color=INK,
               lw=2, where="post", zorder=2)
    for color, marker in [(HOST, "o"), (EXPLORE, "o"), (REFINE, "s")]:
        mask = sources[:len(x)] == color
        chart.scatter(x[mask], gaps[origin:count][mask], color=color, marker=marker, lw=0,
                      s=82 if color == REFINE else 15, alpha=1 if color == REFINE else .72, zorder=3)
    if evaluating:
        color = sources[len(x) - 1]
        chart.axvline(count, color=color, lw=1, alpha=.45)
        chart.plot(count, gaps[count - 1], "s" if color == REFINE else "o", ms=12,
                   color=color, mec="white", mew=1.4, zorder=4, clip_on=False)


def footer(ax, stage, batch, gaps, count):
    if stage == "fit":
        number, title = 1, "Fit"
        message = f"Estimate the Jacobian from {batch.fit_size} past trials."
    elif stage == "propose":
        number, title = 2, "Propose"
        message = ("One Jacobian guides both refinement and exploration." if batch.refined
                   else "Reuse the fitted curvature to explore new points.")
    elif stage == "evaluate":
        number, title = 3, "Evaluate"
        message = "Compare each new score with the best so far."
        first = (batch.generation - 1) * POPULATION
        if batch.refined and gaps[first] < gaps[:first].min():
            message = f"Trial {first + 1} improves the best solution."
            if gaps[first] <= TARGET:
                message = f"Trial {first + 1} reaches the target."
    else:
        number, title = 4, "Update"
        message = f"CMA-ES updates its search distribution using {POPULATION} scores."

    ax.axhspan(0, 107, color=INK)
    ax.add_patch(Circle((72, 54), 22, color="#D8E1FF"))
    label(ax, 72, 54, number, 15, INK, True)
    label(ax, 116, 54, title, 17, "white", True, "left")
    ax.plot([267, 267], [31, 77], color="#475271", lw=1.3)
    label(ax, 305, 54, message, 16, "white", ha="left")
    best = np.min(gaps[:count])
    mantissa, exponent = f"{best:.2e}".split("e")
    superscript = str(int(exponent)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    label(ax, 1230, 75, "Trials", 12, "#C4CCE0", ha="right")
    label(ax, 1230, 37, count, 17, "white", True, "right")
    label(ax, 1468, 75, "Best gap", 12, "#C4CCE0", ha="right")
    label(ax, 1468, 37, f"{mantissa} × 10{superscript}", 17,
          "#67E3C2" if best <= TARGET else "white", True, "right")


def draw(fig, replay_data, frame):
    batches, residuals, gaps = replay_data
    index, stage, step = frame
    batch = batches[index]
    start = (batch.generation - 1) * POPULATION
    done = POPULATION if stage == "update" else step if stage == "evaluate" else 0
    count = start + done
    recorded = count if stage == "update" and step == 1 else start
    fig.clear()
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(0, HEIGHT))
    ax.set_axis_off()
    header(ax, batches, index)
    matrices(ax, residuals, batch, recorded, stage, step)
    next_fit = next((b.generation for b in batches[index + 1:] if b.refined), None)
    population(ax, batch, stage, step, done, next_fit)
    label(ax, 1281, 578, "Gap to optimum", 16, bold=True)
    scores(fig, batches, gaps, count, stage == "evaluate")
    flow(ax, [(1280, 169), (1280, 141), (153, 141), (153, 169)],
         step if stage == "update" else -1, HOST)
    footer(ax, stage, batch, gaps, count)


def main():
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    logging.getLogger("evotorch.core").setLevel(logging.WARNING)
    torch.set_num_threads(1)
    data = replay()
    output = Path("assets/how_janus_works.gif")
    save_animation(output, (WIDTH, HEIGHT), timeline(data[0]), lambda fig, f: draw(fig, data, f))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
