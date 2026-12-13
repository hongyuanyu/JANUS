"""Animate two searches on a 100-D regularized least-squares problem.

From the repository root run: python -m examples.search_3d
After both runs finish, fit a common PCA basis. The camera moves around
the trajectories while the axes and the projection stay fixed.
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
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from PIL import Image, ImageColor

if __package__:
    from .convergence import TARGET, run
else:
    from convergence import TARGET, run


WEIGHTS = np.linspace(1., 5., 100)
TOLERANCE = .01  # Absolute parameter error on [0, 1], separate from the loss target.
POPULATION = 17  # Default CMA-ES population for 100 variables.
GENERATIONS = 150
BUDGET = POPULATION * GENERATIONS
SEED = 0
WIDTH, HEIGHT = 1500, 800
INK, MUTED, GRID = "#152039", "#526079", "#DDE3EF"
SHARED, GOAL = "#3950DD", "#818BFF"
COLORS = ("#E7511D", "#008780")
NAMES = ("JANUS", "CMA-ES")
MARKERS = ("s", "o")


@dataclass
class Replay:
    gaps: np.ndarray
    paths: np.ndarray
    variance: float
    within_tolerance: np.ndarray
    ranked_gaps: np.ndarray


def benchmark():
    runs = [run(SEED, baseline=b, weights=WEIGHTS, startup=POPULATION, budget=BUDGET)
            for b in (False, True)]
    gaps, points = (np.stack(a) for a in zip(*runs))
    np.testing.assert_array_equal(points[0, :POPULATION], points[1, :POPULATION])
    return gaps, points


def analyze(gaps, points):
    """Score each trial before projecting the best solutions into three dimensions."""
    optimum = WEIGHTS / (1 + WEIGHTS)
    errors = points - optimum
    residuals = errors * np.sqrt((1 + WEIGHTS) / len(WEIGHTS))
    loss = np.sum(residuals ** 2, axis=-1)
    np.testing.assert_allclose(np.minimum.accumulate(loss, axis=1), gaps, atol=1e-14)
    # Rank the actual evaluations in each batch, including those that did not improve the best.
    ranked = np.sort(loss.reshape(len(points), -1, POPULATION), axis=-1)

    # The path and the parameter map must refer to the same trial, even in a tie.
    improved = np.diff(gaps, axis=1, prepend=np.inf) < 0
    best = np.maximum.accumulate(np.where(improved, np.arange(gaps.shape[1]), 0), axis=1)
    indices = np.arange(len(points))[:, None], best[:, POPULATION - 1::POPULATION]
    within = np.abs(errors[indices]) <= TOLERANCE

    # Fit a shared PCA basis, keeping the known optimum at the origin.
    pooled = residuals.reshape(-1, len(WEIGHTS))
    _, s, vt = np.linalg.svd(pooled - pooled.mean(axis=0), full_matrices=False)
    basis = vt[:3].T
    # PCA signs are arbitrary. Place the common starting population on the left.
    start = residuals[0, :POPULATION].mean(axis=0) @ basis
    basis *= np.where(start < 0, -1, 1) * [-1, 1, 1]
    paths = residuals[indices] @ basis
    return Replay(gaps, paths, np.sum(s[:3] ** 2) / np.sum(s ** 2), within, ranked)


def segments(paths):
    """Draw the identical prefix once. Both branches begin at the last shared point."""
    same = np.all(paths[0] == paths[1], axis=1)
    split = np.count_nonzero(np.logical_and.accumulate(same))
    yield paths[0, :split], SHARED
    if split < paths.shape[1]:
        for path, color in zip(paths, COLORS):
            yield path[split - 1:], color


def trace(ax, xy):
    for line, color in segments(xy):
        ax.plot(*line.T, color=color, lw=2.1, marker="o", ms=4.8, mfc="white", mew=1.2,
                solid_capstyle="round", zorder=4)
    ax.plot(*xy[0, 0], "o", ms=9, mfc="white", mec=INK, mew=1.5, zorder=5)
    if np.array_equal(xy[0, -1], xy[1, -1]):
        ax.plot(*xy[0, -1], "o", ms=10, color=SHARED, mec="white", zorder=6)
        return
    for i in (1, 0):
        ax.plot(*xy[i, -1], MARKERS[i], ms=12 if i else 8,
                color=COLORS[i], mec="white", mew=1, zorder=6)


def space(ax, paths, phase):
    """An orthographic view of the PC1/PC2/PC3 box, with a slow orbit."""
    az, el = np.radians([32 + 17 * np.sin(2 * np.pi * phase),
                         26 - 6 * np.sin(np.pi * phase) ** 2])
    rotation = np.array([[np.cos(az), np.sin(az), 0],
                         [-np.sin(az) * np.sin(el), np.cos(az) * np.sin(el), np.cos(el)]])
    lo, hi = np.array([-.6, -.25, -.15]), np.array([.1, .2, .2])
    scale = 840

    def camera(p):
        return (np.asarray(p) - (lo + hi) / 2) @ rotation.T * scale + [430, 365]

    def edge(a, b, color=GRID, lw=.8, **kwargs):
        ax.plot(*camera([a, b]).T, color=color, lw=lw, **kwargs)

    # Floor, rear wall and left wall of the data volume.
    x, y, z = lo
    X, Y, Z = hi
    floor = [[x, y, z], [X, y, z], [X, Y, z], [x, Y, z]]
    ax.fill(*camera(floor).T, color="#EFF2FF", lw=0)
    ticks = [np.arange(-6, 2) / 10, np.arange(-2, 3) / 10, np.arange(-1, 3) / 10]
    for u in ticks[0]:
        edge([u, y, z], [u, Y, z])
        edge([u, Y, z], [u, Y, Z])
    for v in ticks[1]:
        edge([x, v, z], [X, v, z])
        edge([x, v, z], [x, v, Z])
    for w in ticks[2]:
        edge([x, y, w], [x, Y, w])
        edge([x, Y, w], [X, Y, w])
    edge([x, y, Z], [X, y, Z], lw=.6)
    edge([X, y, Z], [X, Y, Z], lw=.6)
    edge([X, y, z], [X, y, Z], lw=.6)
    for i, (a, b, offset) in enumerate([
        (lo, [X, y, z], [-4, -19]), ([X, y, z], [X, Y, z], [18, -12]),
        (lo, [x, y, Z], [-23, 0]),
    ]):
        edge(a, b, "#929EB5", 1)
        for tick in ticks[i]:
            p = np.array(a)
            p[i] = tick
            ax.text(*(camera(p) + offset), f"{tick:g}", color=MUTED,
                    size=11, va="center", ha="center")
        start, end = camera([a, b])
        dx, dy = end - start
        angle = np.degrees(np.arctan2(dy, dx))
        center = (start + end) / 2 + np.array(offset) * 2.55
        ax.text(*center, f"PC{i + 1}", rotation=angle, size=14,
                ha="center", va="center", color=INK)

    # The 100-D target ball projects to a 3-D ball. Draw its great circles.
    ax.add_patch(Circle(camera([0, 0, 0]), scale * np.sqrt(TARGET),
                        fc="#D9DDFF", ec=GOAL, alpha=.8, lw=1.2, zorder=3))
    theta = np.linspace(0, 2 * np.pi, 80)
    ring = np.sqrt(TARGET) * np.stack([np.cos(theta), np.sin(theta), np.zeros_like(theta)], axis=1)
    for axis in range(3):
        ax.plot(*camera(np.roll(ring, axis, axis=1)).T, color=GOAL, lw=.75, alpha=.7, zorder=3)
    for line, color in segments(paths):
        shadow = line.copy()
        shadow[:, 2] = z
        ax.plot(*camera(shadow).T, color=color, lw=1.2, alpha=.28)
        point = line[-1]
        edge(point, [*point[:2], z], color, lw=1, ls=(0, (3, 3)), alpha=.7)
    xy = camera(paths)
    trace(ax, xy)
    ax.text(*(xy[0, 0] + [0, 17]), "Start", color=INK, ha="center", size=12)


def panel(fig, bottom, title):
    ax = fig.add_axes([930 / WIDTH, bottom / HEIGHT, 518 / WIDTH, 150 / HEIGHT])
    ax.set_title(title, size=16, weight="bold", color=INK, loc="left", pad=13)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#A6B1C4")
    ax.set_axisbelow(True)
    ax.grid(axis="y", lw=.8, color=GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=11, pad=5)
    return ax


def parameter_maps(ax, within):
    """One fixed grid position per coordinate of the best solution so far."""
    ax.text(930, 505, "Parameters near optimum", size=16, weight="bold", color=INK)
    ax.text(1448, 507, f"Error ≤ {TOLERANCE:g}", ha="right", color=SHARED, size=13)
    rows, columns = np.divmod(np.arange(len(WEIGHTS)), 10)
    for x, mask, color, name in zip([937, 1215], within, COLORS, NAMES):
        ax.scatter(x + 15 * columns, 465 - 15 * rows, s=76, marker="s", lw=0,
                   c=np.where(mask, color, GRID))
        ax.text(x + 163, 427, name, size=13, color=MUTED)
        ax.text(x + 161, 388, str(mask.sum()), size=25, color=color, weight="bold")
        ax.text(x + 163, 359, f"of {len(mask)}", size=12, color=MUTED)


def candidate_gaps(fig, ranked):
    """Compare all 17 trials by rank. The target band stays visible down to zero."""
    chart = panel(fig, 77, "Candidates on target")
    chart.set_yscale("symlog", linthresh=TARGET)
    chart.set(xlim=(.4, POPULATION + .6), ylim=(-.15 * TARGET, 1.2))
    chart.set_yticks([0, TARGET, .01, .1, 1], ["0", "10⁻³", "10⁻²", "10⁻¹", "1"])
    chart.minorticks_off()
    chart.set_xticks([1, 5, 9, 13, POPULATION])
    chart.set_xlabel("This generation, ranked from best to worst", color=INK, size=12)
    chart.set_ylabel("Gap", color=INK, size=12)
    chart.axhspan(0, TARGET, color="#EFF2FF", lw=0)
    chart.axhline(TARGET, color=GOAL, lw=1.5, ls=(0, (4, 3)))
    for i, (values, color, marker) in enumerate(zip(ranked, COLORS, MARKERS)):
        hits = values <= TARGET
        # Offset the markers so both methods remain visible even for identical results.
        x = np.arange(1, POPULATION + 1) + (i - .5) * .38
        chart.scatter(x, values, marker=marker, s=34, ec=color, lw=1.3,
                      fc=np.where(hits, color, "white"), zorder=3)
        chart.plot(.64 + i * .21, 1.175, marker, color=color, ms=6,
                   transform=chart.transAxes, clip_on=False)
        chart.text(.79 + i * .21, 1.13, f"{hits.sum()}/{POPULATION}",
                   transform=chart.transAxes, color=color, ha="right", size=14, weight="bold")


def draw(fig, replay, generation):
    fig.clear()
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(0, HEIGHT))
    ax.set_axis_off()
    count = generation * POPULATION
    ax.text(47, 742, "100-D search trajectories", size=21, weight="bold", color=INK)
    ax.text(816, 742, f"Gen {generation}  ·  {count:,} evaluations", size=15, ha="right", color=MUTED)
    for x, color, name, marker in zip([49, 265, 437], [SHARED, *COLORS],
                                     ["Shared path", *NAMES], ["o", *MARKERS]):
        ax.plot([x, x + 30], [695, 695], lw=2, color=color)
        ax.plot(x + 15, 695, marker, color=color, ms=7, mec="white")
        ax.text(x + 40, 695, name, va="center", color=INK, size=13)
    ax.add_patch(Circle((619, 695), 9, fc="#D9DDFF", ec=GOAL))
    ax.text(640, 695, "Projected target", va="center", color=INK, size=13)

    space(ax, replay.paths[:, :generation], generation / GENERATIONS)
    parameter_maps(ax, replay.within_tolerance[:, generation - 1])
    candidate_gaps(fig, replay.ranked_gaps[:, generation - 1])
    chart = panel(fig, 595, "Best gap to optimum")
    ax.text(1448, 765, "Target ≤ 10⁻³", ha="right", color=SHARED, size=13)
    chart.set_yscale("log")
    chart.set(xlim=(0, BUDGET), ylim=(1e-16, 4))
    chart.minorticks_off()
    chart.set_xticks([0, 500, 1000, 1500, 2000, BUDGET])
    chart.xaxis.set_major_formatter("{x:,.0f}")
    chart.set_yticks([1, 1e-3, 1e-9, 1e-15])
    chart.set_xlabel("Evaluations", fontsize=12, color=INK)
    chart.axhline(TARGET, color=GOAL, lw=1.5, ls=(0, (4, 3)))
    shared = np.array_equal(replay.gaps[0, :count], replay.gaps[1, :count])
    for i in (1, 0):
        g = replay.gaps[i, :count]
        color = SHARED if shared else COLORS[i]
        chart.step(np.arange(1, count + 1), g, where="post", color=color, lw=1.8)
        chart.plot(count, g[-1], MARKERS[i], color=color, ms=6, clip_on=False)
        hits = np.flatnonzero(g <= TARGET)
        if hits.size:
            trial = hits[0] + 1
            point = (trial, g[trial - 1])
            chart.plot(*point, MARKERS[i], color=COLORS[i], mec="white", ms=7)
            chart.annotate(f"{trial:,}", point, textcoords="offset points", xytext=(-6, -17),
                           ha="right", size=12, weight="bold", color=COLORS[i])


def save_animation(output, size, timeline, draw_frame):
    """Encode the two README replays with a consistent plot palette."""
    fig = Figure(figsize=(size[0] / 100, size[1] / 100), dpi=95)
    FigureCanvasAgg(fig)
    frames, delays = [], []
    # The complete preview frame supplies one palette for the entire animation.
    for frame, delay in timeline:
        draw_frame(fig, frame)
        fig.canvas.draw()
        rgb = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
        if not frames:
            palette = rgb.quantize(colors=80)
            # Dense heatmaps can crowd the line and marker colors out of the palette.
            accents = ["white", INK, MUTED, GRID, SHARED, GOAL, *COLORS]
            exact = [v for color in accents for v in ImageColor.getrgb(color)]
            palette.putpalette(palette.getpalette()[:80 * 3] + exact)
        frames.append(rgb.quantize(palette=palette, dither=Image.Dither.NONE))
        delays.append(delay)
    output.parent.mkdir(exist_ok=True, parents=True)
    frames[0].save(output, save_all=True, append_images=frames[1:], loop=0,
                   duration=delays, optimize=True)


def timeline(replay):
    """Pause on first hits, complete parameter maps and the first all-hit batches."""
    delays = np.full(GENERATIONS, 90)
    for event in (replay.ranked_gaps[:, :, 0] <= TARGET,
                  replay.within_tolerance.all(axis=2),
                  replay.ranked_gaps[:, :, -1] <= TARGET):
        for method in event:
            frames = np.flatnonzero(method)
            if frames.size:
                delays[frames[0]] = 1000
    # Use the finished frame as the poster, then replay every generation in order.
    delays[-1] = 950
    return [(GENERATIONS, 950), *enumerate(delays.tolist(), start=1)]


def main():
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    logging.getLogger("evotorch.core").setLevel(logging.WARNING)
    torch.set_num_threads(1)
    replay = analyze(*benchmark())
    print(f"Three PCs capture {replay.variance:.1%} of pooled variance")
    for name, curve in zip(NAMES, replay.gaps):
        hits = np.flatnonzero(curve <= TARGET)
        print(name, "first hit", hits[0] + 1 if hits.size else "not reached")

    output = Path("assets/search_3d.gif")
    save_animation(output, (WIDTH, HEIGHT), timeline(replay), lambda fig, n: draw(fig, replay, n))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
