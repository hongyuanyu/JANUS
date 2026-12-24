"""Render a static comparison from the audited CSVs."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager


def plot(data, output):
    name = "Microsoft YaHei"
    cn = any(f.name == name for f in font_manager.fontManager.ttflist)
    if cn:
        plt.rcParams["font.family"] = ["DejaVu Sans", name]
    plt.rcParams["axes.unicode_minus"] = False
    color, muted, line, ink = "#006D6B", "#556777", "#DFE7EC", "#172F45"
    a = pd.read_csv(data / "nist_summary.csv").set_index("method").sort_values("rate")
    b = pd.read_csv(data / "bal_summary.csv")
    b = b[b.start == 0].pivot(index="method", columns="scale", values="test")
    b = b.sort_values(50, ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.45), dpi=160)
    fig.subplots_adjust(left=.113, right=.975, top=.726, bottom=.132, wspace=.39)

    def label(zh, en):
        return zh if cn else en

    def text(x, y, s, **kw):
        fig.text(x, y, s, va="center", **kw)

    text(.024, .936, "JANUS   /   " + label("公开非线性实测数据", "Nonlinear fits on observed data"),
         color=ink, fontsize=18, fontweight="bold")
    text(.975, .936, "NIST StRD     +     BAL Dubrovnik", color=muted, fontsize=11, ha="right")
    fig.add_artist(plt.Line2D([.024, .975], [.873, .873], transform=fig.transFigure, color=line))
    for index, (ax, df) in enumerate(zip(axes, [a, b])):
        pos = ax.get_position()
        left = pos.x0 - .089
        title = [label("18 组非线性回归  ·  达标率越高越好", "18 nonlinear fits  /  Higher hit rate is better"),
                 label("144 维影像校准  ·  验证误差越低越好", "144-D calibration  /  Lower held-out error is better")][index]
        text(left, .809, title, color=ink, fontsize=13, fontweight="bold")
        x = np.arange(len(df))
        ax.set_ylim(-.6, 7.6)
        ax.set_yticks(x, df.index)
        ax.set_axisbelow(True)
        ax.grid(axis="x", lw=.7, color=line, zorder=0)
        ax.tick_params(axis="both", length=0, labelsize=10, colors=muted, pad=9)
        ax.spines[:].set_visible(False)
        for tick in ax.get_yticklabels():
            if tick.get_text() == "JANUS":
                tick.set_color(color)
                tick.set_fontweight("bold")
        if index == 0:
            values = df.rate.to_numpy() * 100
            ax.set_xlim(0, 116)
            ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
            for i, (key, v) in enumerate(zip(df.index, values)):
                selected = key == "JANUS"
                ax.barh(i, v, height=.45, color=color if selected else "#93A9BC")
                ax.text(v+2, i, f"{v:.1f}%", va="center", color=color if selected else ink,
                        fontsize=10, fontweight="bold" if selected else "normal")
            text(left, .044, label("每维 100 次评估  ·  残差平方和不超过 NIST 参考值的 101%",
                                    "100 calls per variable  /  SSE at most 1.01 × NIST reference"),
                 fontsize=9.5, color=muted)
        else:
            ax.set_xlim(4, 12.95)
            ax.set_xticks([4, 5, 6, 7, 8, 9, 10])
            ax.axvline(10.084186, color=muted, lw=.9, ls=":")
            for i, key in enumerate(df.index):
                v, w = df.loc[key, [1, 50]]
                selected = key == "JANUS"
                c = color if selected else ink
                ax.plot([v, w], [i, i], color=color if selected else "#A5B7C9", lw=2)
                ax.scatter(v, i, s=62, facecolor="white", edgecolor=c, lw=1.5, zorder=3)
                ax.scatter(w, i, s=27, color=c, zorder=4)
                ax.text(12.90, i, f"{v:.2f} → {w:.2f}", color=c, va="center", ha="right",
                        fontsize=9.5, fontweight="bold" if selected else "normal")
            text(left, .044, label("○ 144 次评估    ● 7,200 次评估    虚线为初始误差    单位为像素",
                                    "○ 144 calls    ● 7,200 calls    Dotted line = initial error    Pixels"),
                 fontsize=9.5, color=muted)
    fig.savefig(output, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path)
    args = p.parse_args()
    plot(args.results, args.results / "comparison.png")
