"""SphereInt as illustrated by Hamano et al., GECCO 2022.

In a separate virtual environment, install the proposed cmaes integration
from https://github.com/CyberAgentAILab/cmaes/pull/237 and run from the JANUS root.

    python -m pip install numpy scipy matplotlib pillow "git+https://github.com/hongyuanyu/cmaes.git@1adb34e69a1eb62f00154e558ae86751561d5d39"
    python -m examples.sphere_int

The GIF, stills and CSV files are written to dist/sphere-int/.
https://github.com/EvoConJP/CMA-ES_with_Margin#demonstration
https://github.com/CyberAgentAILab/cmaes#cma-es-with-margin-hamano-et-al-2022

This is a new, seeded experiment with the cmaes package. The demo's
initial distribution and random seed are choices for this illustration.
"""

import csv
from pathlib import Path

import numpy as np
from cmaes import CMA, JANUS, CMAwM
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Rectangle
from PIL import Image

START = np.array([0.5, 2.0])
SIGMA = 0.15
POP = 6
GENERATIONS = 30
BOUND = 100


def sphere_int(seed, method):
    """Use continuous search coordinates, including when scoring rounded residuals."""
    margin = method == "CMA-ES with Margin"
    guided = method == "JANUS"
    kwargs = {
        "mean": START.copy(),
        "sigma": SIGMA,
        "seed": seed,
        "population_size": POP,
    }
    if margin:
        search = CMAwM(
            **kwargs,
            bounds=np.array([[-np.inf, np.inf], [-BOUND, BOUND]]),
            steps=np.array([0.0, 1.0]),
        )
        host = search._cma
    else:
        host = CMA(**kwargs)
        search = JANUS(host) if guided else host
    best = np.inf
    history = []
    for _ in range(GENERATIONS):
        # Track the Gaussian before rounding, including the CMAwM scale correction.
        # For JANUS this describes the host draws only.
        center = host.mean.copy()
        scale = search._A.copy() if margin else np.ones(2)
        cov = host._sigma**2 * host._C * np.outer(scale, scale)
        batch, latent, evaluated = [], [], []
        for _ in range(POP):
            if margin:
                x, raw = search.ask()
            else:
                raw = search.ask()
                x = raw.copy()
                # Mirror CMAwM's convention at a tie (round toward the smaller integer).
                x[1] = np.clip(np.ceil(x[1] - 0.5), -BOUND, BOUND)
            z = center + (raw - center) * scale
            assert abs(z[1]) < BOUND and np.ceil(z[1] - 0.5) == x[1]
            loss = float(x @ x)
            best = min(best, loss)
            # The JANUS wrapper ranks by ||x||^2. All three methods use
            # the same objective and only pass unrounded coordinates to CMA.
            batch.append((raw, x.copy() if guided else loss))
            latent.append(z)
            evaluated.append(x)
        history.append(
            {
                "center": center,
                "cov": cov,
                "latent": np.array(latent),
                "points": np.array(evaluated),
                "best": best,
            }
        )
        search.tell(batch)
    return history


HERE = Path("dist/sphere-int")
COLORS = ("#205ac8", "#cc5704", "#008573")
METHODS = ("CMA-ES", "CMA-ES with Margin", "JANUS")
INK, MUTED, RED = "#14273e", "#50657d", "#e42848"
SEED = 1


def ellipse(state):
    # For a 2D Gaussian, chi2.ppf(0.95, 2) == -2 log(0.05).
    vals, vecs = np.linalg.eigh(state["cov"])
    width, height = 2 * np.sqrt(-2 * np.log(0.05) * vals)
    theta = np.degrees(np.arctan2(*vecs[::-1, 0]))
    return Ellipse(
        state["center"],
        width,
        height,
        angle=theta,
        fill=False,
        edgecolor=INK,
        linewidth=1.8,
        linestyle=(0, (4, 3)),
        zorder=3,
    )


def setup():
    fig = Figure(figsize=(13.6, 6.2), dpi=100, facecolor="white")
    canvas = FigureCanvasAgg(fig)
    fig.text(0.046, 0.93, "SphereInt", fontsize=21, color=INK, weight="bold")
    fig.text(
        0.18, 0.93, r"$f(x, z) = x^2 + \mathrm{round}(z)^2$", fontsize=16, color=MUTED
    )
    status = fig.text(0.955, 0.936, "", fontsize=12.5, color=INK, ha="right")
    fig.add_artist(
        Line2D(
            [0.046, 0.955], [0.898, 0.898], transform=fig.transFigure, color="#d4dfea"
        )
    )
    panels = []
    xlim, ylim = (-2.16, 2.16), (-2.76, 4.22)
    cmap = LinearSegmentedColormap.from_list(
        "plateaus", ["#fbfdff", "#e8f3fd", "#c5def4", "#a2c6e8"]
    )
    x = np.linspace(*xlim, 540)
    z = np.linspace(*ylim, 550)
    loss = np.sqrt(x[None, :] ** 2 + np.round(z[:, None]) ** 2)
    for j, (name, col) in enumerate(zip(METHODS, COLORS)):
        left = 0.05 + 0.323 * j
        ax = fig.add_axes([left, 0.228, 0.283, 0.568])
        ax.imshow(
            loss,
            cmap=cmap,
            origin="lower",
            extent=(*xlim, *ylim),
            interpolation="nearest",
            aspect="auto",
            vmin=0,
            vmax=4.5,
        )
        for row in range(-2, 5):
            ax.axhline(row - 0.5, color="#8aaccb", lw=0.8, alpha=0.88)
            ax.axhline(row, color="#90abc8", lw=0.75, alpha=0.65, ls=":")
        ax.axvline(0, color="#adc5db", lw=0.75, ls=":")
        ax.set(xlim=xlim, ylim=ylim, xticks=range(-2, 3), yticks=range(-2, 5))
        ax.tick_params(length=0, pad=6, labelsize=10.5, colors=MUTED)
        for sp in ax.spines.values():
            sp.set_edgecolor("#adc4dc")
        ax.set_xlabel(
            "Continuous coordinate  $x$", fontsize=11, color=MUTED, labelpad=4
        )
        if j == 0:
            ax.set_ylabel("Integer levels", fontsize=11, color=MUTED, labelpad=6)
        fig.text(left, 0.83, name, color=col, fontsize=14.5, weight="bold")
        best = fig.text(
            left + 0.283, 0.832, "Best  —", ha="right", color=INK, fontsize=11.5
        )
        ax.scatter(
            0, 0, marker="*", s=335, c=RED, edgecolors="white", lw=1.15, zorder=9
        )
        ax.scatter(
            *START, s=46, c=INK, marker="s", edgecolors="white", lw=1.1, zorder=4
        )
        (line,) = ax.plot([], [], lw=1.9, color=col, alpha=0.65, zorder=3)
        (center,) = ax.plot(
            [], [], marker="x", color=INK, ms=8, markeredgewidth=1.9, zorder=6
        )
        latent = ax.scatter(
            [], [], s=49, facecolor="white", edgecolor=col, lw=1.65, zorder=5
        )
        points = ax.scatter(
            [], [], s=91, facecolor=col, edgecolor="white", lw=1.15, zorder=7
        )
        links = ax.vlines([], [], [], color=col, lw=1.5, alpha=0.85, zorder=4)
        fig.text(left, 0.099, "Samples rounded to zero", color=INK, fontsize=11.3)
        count_label = fig.text(
            left + 0.283, 0.099, "", ha="right", color=col, weight="bold", fontsize=12
        )
        for c in ("#e3ebf4", col):
            bar = Rectangle(
                (left, 0.071), 0.283, 0.011, transform=fig.transFigure, fc=c, ec="none"
            )
            fig.add_artist(bar)
        panels.append((ax, best, line, center, latent, points, links, count_label, bar))

    def key(marker, label, color=INK, fill="white", size=7):
        return Line2D(
            [],
            [],
            marker=marker,
            label=label,
            ms=size,
            ls="none",
            mew=1.2,
            markerfacecolor=fill,
            markeredgecolor=color,
        )

    handles = [
        key("s", "Start", fill=INK, size=5),
        key("o", "Before rounding"),
        key("o", "Evaluated", fill=INK),
        key("x", "Mean"),
        Line2D([], [], lw=1.6, color=INK, ls="--", label="95% CMA ellipse"),
        key("*", "Optimum", color=RED, fill=RED, size=11),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        frameon=False,
        fontsize=11.4,
        labelcolor=MUTED,
        handletextpad=0.36,
        columnspacing=1.6,
        borderaxespad=0.13,
    )
    return canvas, status, panels


def render(runs):
    canvas, status, panels = setup()
    frames, durations = [], []
    for i in range(GENERATIONS):
        for hist, panel in zip(runs, panels):
            ax, best, line, center, latent, points, links, count_label, bar = panel
            state = hist[i]
            if len(ax.patches):
                ax.patches[0].remove()
            ax.add_patch(ellipse(state))
            line.set_data(*np.array([h["center"] for h in hist[: i + 1]]).T)
            center.set_data(*state["center"][:, None])
            latent.set_offsets(state["latent"])
            points.set_offsets(np.empty((0, 2)))
            links.set_segments([])
            bar.set_width(0)
            count_label.set_text("—")
        for reveal in (False, True):
            n = (i + int(reveal)) * POP
            status.set_text(
                f"Generation  {i + 1:02d} / {GENERATIONS}       •       {n} evaluations"
            )
            for hist, panel in zip(runs, panels):
                ax, best, line, center, latent, points, links, count_label, bar = panel
                state = hist[i]
                if reveal:
                    hits = np.count_nonzero(state["points"][:, 1] == 0)
                    bar.set_width(0.283 * hits / POP)
                    count_label.set_text(f"{hits} / {POP}")
                    points.set_offsets(state["points"])
                    links.set_segments(
                        np.stack((state["latent"], state["points"]), axis=1)
                    )
                    value = state["best"]
                    best.set_text(
                        "Best  "
                        + (f"{value:.4f}" if value >= 0.001 else f"{value:.2e}")
                    )
            canvas.draw()
            if reveal and i + 1 in (6, 10, 18, 30):
                canvas.print_png(HERE / f"generation-{i + 1:02d}.png")
            frame = Image.fromarray(np.asarray(canvas.buffer_rgba())[:, :, :3])
            frames.append(
                frame.quantize(192)
                if not frames
                else frame.quantize(palette=frames[0], dither=0)
            )
            durations.append(200 if not reveal else (500 if i < 10 else 250))
    durations[-1] = 2400
    frames[0].save(
        HERE / "sphere-int.gif",
        save_all=True,
        append_images=frames[1:],
        loop=0,
        duration=durations,
    )


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    runs = [sphere_int(SEED, m) for m in METHODS]
    np.testing.assert_allclose(runs[0][0]["latent"], runs[1][0]["latent"])
    with (HERE / "trajectory.csv").open("w", newline="", encoding="utf8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "method",
                "generation",
                "sample",
                "x",
                "z_before",
                "z_rounded",
                "loss",
                "best_through_generation",
            ]
        )
        for name, hist in zip(METHODS, runs):
            for g, h in enumerate(hist, 1):
                for j, (z, x) in enumerate(zip(h["latent"], h["points"]), 1):
                    writer.writerow([name, g, j, x[0], z[1], x[1], x @ x, h["best"]])
            print(name, hist[-1]["best"])
    # Repeat under identical budgets to distinguish a seeded illustration
    # from a result over many initial random streams.
    with (HERE / "paired-seeds.csv").open("w", newline="", encoding="utf8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "seed",
                "method",
                "evals",
                "first_generation_at_zero_integer",
                "best_loss",
                "hit_1e-4",
            ]
        )
        for seed in range(1, 21):
            pair = runs if seed == SEED else [sphere_int(seed, m) for m in METHODS]
            for other in pair[1:]:
                np.testing.assert_allclose(pair[0][0]["latent"], other[0]["latent"])
            # With population size 6 the first guided batch is generation 9.
            for g in range(8):
                np.testing.assert_array_equal(
                    pair[0][g]["points"], pair[2][g]["points"]
                )
            for name, hist in zip(METHODS, pair):
                first = next(
                    (
                        g
                        for g, h in enumerate(hist, 1)
                        if (h["points"][:, 1] == 0).any()
                    ),
                    None,
                )
                best = hist[-1]["best"]
                writer.writerow(
                    [seed, name, GENERATIONS * POP, first, best, int(best <= 1e-4)]
                )
    render(runs)


if __name__ == "__main__":
    main()
