"""Render trajectory overlays and per-flight mean errors from score.py output."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D

ink, slate, grid = "#142F45", "#496479", "#DCE6EF"
teal, orange, blue, purple = "#007D71", "#D66721", "#3160AD", "#8753A5"
zh = any(f.name == "Microsoft YaHei" for f in font_manager.fontManager.ttflist)
if zh:
    plt.rcParams["font.family"] = ["DejaVu Sans", "Microsoft YaHei"]
plt.rcParams.update({"axes.unicode_minus": False, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": grid, "text.color": ink,
                     "xtick.color": slate, "ytick.color": slate, "axes.labelcolor": slate,
                     "font.size": 10})


def txt(chinese, english):
    return chinese if zh else english


def curve(ax):
    ax.grid(color=grid, linewidth=.65)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6)


def segments(data, flight, scenario="regular"):
    i = 0
    while (prefix := f"{scenario}_{flight}_{i}_") + "time" in data:
        yield prefix
        i += 1


def series(ax, data, flight, height=False):
    for p in segments(data, flight):
        for key, color, lw, style in [("CMA-ES_630", orange, 1.25, "-"),
                                     ("JANUS_630", teal, 2.1, "-"), ("truth", ink, 1.5, "--")]:
            pos = data[p+key]
            t = data[p+"time"]
            # No lines across window boundaries or unscored long gaps.
            breaks = np.flatnonzero(np.diff(t) > .16)+1
            x, y = (t, pos[:, 2]) if height else (pos[:, 0], pos[:, 1])
            ax.plot(np.insert(x, breaks, np.nan), np.insert(y, breaks, np.nan),
                    c=color, lw=lw, ls=style, alpha=.86 if key.startswith("CMA") else 1.)
    curve(ax)
    if height:
        ax.set_ylim(-.1, 3.1)
        ax.set_yticks([0, 1, 2, 3])
        ax.set_xlabel(txt("日志时间（秒）", "Log time (s)"))
        ax.set_ylabel("Z (m)")
    else:
        ax.set_aspect("equal")
        bound = max(2.5, np.ceil(max(abs(x) for x in ax.dataLim.get_points().ravel())*2)/2)
        ax.set_xlim(-bound, bound)
        ax.set_ylim(-bound, bound)
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")


def legend(fig, pos):
    items = [Line2D([], [], label=l, color=c, ls=s, lw=2) for l,c,s in
             [("OptiTrack", ink, "--"), ("JANUS", teal, "-"), ("CMA-ES", orange, "-")]]
    fig.legend(handles=items, loc="upper right", ncol=3, frameon=False, bbox_to_anchor=pos)


def long_plot(folder):
    table = pd.read_csv(folder / "long_by_flight.csv", dtype={"flight": str})
    by = table.pivot(index="flight", columns=["method", "budget"], values="rmse")
    x, y = by["CMA-ES", 6300], by["JANUS", 630]
    wins = int((y < x).sum())
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.9), dpi=150)
    fig.subplots_adjust(left=.08, right=.964, top=.76, bottom=.18, wspace=.28)
    fig.text(.04, .917, txt("评估预算相差十倍，定位误差相差多少？",
                            "Localization accuracy with a tenfold difference in budget"),
             fontsize=17, weight="bold")
    fig.text(.04, .856, txt("常规测距   /   21 次飞行   /   各次飞行取 5 个种子的中位数",
                            "Regular UWB logs   /   21 flights   /   Median of five seeds per flight"),
             fontsize=10.5, color=slate)
    for method, c in [("CMA-ES", orange), ("JANUS", teal)]:
        vals = by[method].mean()
        xx = np.arange(4)
        left.plot(xx, vals, marker="o", lw=2.4, c=c, ms=6, label=method)
        for i, v in enumerate(vals):
            offset = .17 if method == "CMA-ES" and i == 1 else 0.
            left.text(i + offset, v + (.047 if method == "CMA-ES" else -.066),
                      f"{v:.3f}", color=c, weight="bold", ha="center", fontsize=10)
    left.set_ylim(.45, 1.33)
    left.set_xlim(-.30, 3.35)
    left.legend(frameon=False, loc="upper right")
    left.set_xticks(range(4), ["630", "1,260", "3,150", "6,300"])
    left.set_xlabel(txt("每个时间窗的评估上限", "Call cap per window"))
    left.set_ylabel(txt("三维 RMSE 的均值（米）", "Mean 3D RMSE (m)"))
    left.set_title(txt("相同预算下的平均误差", "Same budget, average error"), loc="left", pad=12)
    right.plot([.29, .82], [.29, .82], ls="--", c=slate, lw=1.1)
    for mask, c, marker in [(y < x, teal, "o"), (y >= x, orange, "D")]:
        right.scatter(x[mask], y[mask], s=49, facecolors=c, edgecolors="white",
                      linewidths=.9, alpha=.9, marker=marker, zorder=3)
    right.set(xlim=(.29,.82), ylim=(.29,.82))
    right.set_aspect("equal")
    right.set_xlabel(txt("CMA-ES 6,300 次（米）", "CMA-ES 6,300 calls (m)"))
    right.set_ylabel(txt("JANUS 630 次（米）", "JANUS 630 calls (m)"))
    right.set_title(txt("每个点代表一次飞行", "Each point is a flight"), loc="left", pad=12)
    right.text(.32, .761, txt(f"CMA-ES 更低   {len(x)-wins} 次", f"CMA-ES lower   {len(x)-wins}"), c=orange, weight="bold")
    right.text(.795, .337, txt(f"JANUS 更低   {wins} 次", f"JANUS lower   {wins}"), c=teal, weight="bold", ha="right")
    curve(left)
    curve(right)
    fig.text(.04,.037,txt("按飞行等权汇总。右图虚线表示两种方法误差相等。评估次数不代表实际运行时间。",
                           "Equal flight weights. Dashed line marks equal error. Call counts do not measure wall time."),
             fontsize=9.5, color=slate)
    fig.savefig(folder/"budget.png")
    plt.close(fig)


def plot(folder):
    if (folder/"long_by_flight.csv").exists():
        long_plot(folder)
    df = pd.read_csv(folder / "summary.csv")
    main = df[(df.scenario == "regular") & ~df.flagged & (df["mode"] == "all")]
    src = np.load(folder / "tracks.npz")
    fig = plt.figure(figsize=(14, 8), dpi=155)
    fig.text(.043, .938, txt("无人机定位   /   真实飞行轨迹与搜索效率",
                             "UWB localization   /   Flight tracks and evaluation budgets"),
             fontsize=18, weight="bold")
    fig.text(.043, .895, txt("TU Delft Crazyflie 2.1   ·   21 次飞行   ·   100 个不重叠时间窗   ·   每窗 63 个变量",
                             "TU Delft Crazyflie 2.1   /   21 flights   /   100 windows   /   63 variables each"),
             fontsize=11, color=slate)
    legend(fig, (.976, .981))
    left = fig.add_axes([.064, .381, .325, .427])
    series(left, src, "100530")
    left.set_title(txt("星形航线俯视图（TWR）", "Star flight (TWR), top view"), loc="left", pad=11)
    low = fig.add_axes([.080, .129, .31, .126])
    series(low, src, "100530", True)
    ax = fig.add_axes([.485, .389, .465, .413])
    curve(ax)
    ax.set_title(txt("三维定位误差随评估预算的变化", "3D position error by budget"), loc="left", pad=15)
    ax.set_xscale("log")
    ax.set_ylim(.45, 1.99)
    ax.set_xlim(12, 750)
    ax.set_xticks([16, 32, 65, 126, 315, 630], labels=["16","32","65","126","315","630"])
    ax.minorticks_off()
    ax.set_ylabel(txt("平均 RMSE（米）", "Mean RMSE (m)"))
    ax.set_xlabel(txt("每个时间窗的评估次数（对数轴）", "Calls per window (log scale)"))
    for name, color, ls in [("CMA-ES", orange, "-"), ("TRF-sparse", "#597B89", ":"),
                            ("DFO-LS", purple, "--"), ("TRF", blue, "-."), ("JANUS", teal, "-")]:
        r = main[(main.method == name) & (main.budget >= 16)].sort_values("budget")
        ax.plot(r.budget, r.rmse, color=color, ls=ls, label=name,
                lw=2.6 if name == "JANUS" else 1.6,
                marker="o" if name == "JANUS" else None, ms=3)
    ax.legend(frameon=False, ncol=3, fontsize=9, loc="upper right", bbox_to_anchor=(1.02,-.20))
    ax.annotate(txt("TRF 第 65 次调用", "TRF, call 65"), xy=(65,.584), xytext=(22,.85),
                arrowprops={"arrowstyle":"->","color":blue},color=blue, fontsize=9)
    fig.text(.484,.167,txt("630 次评估上限下的三维 RMSE（米）","3D RMSE at a 630-call cap (m)"),
             weight="bold", fontsize=11)
    for i, (name, c) in enumerate([("JANUS",teal),("CMA-ES",orange),("TRF",blue),("DFO-LS",purple)]):
        x = .485 + .122*i
        value = main[(main.method==name) & (main.budget==630)].rmse.iloc[0]
        fig.text(x,.125,name,color=c,weight="bold")
        fig.text(x,.083,f"{value:.3f}",color=ink,fontsize=16)
    fig.text(.043,.023,txt("左图为日志 100530、种子 0 的逐窗结果，未跨窗口连线。右图按飞行等权平均，越低越好。",
                            "Left: log 100530, seed 0, independent windows. Right: equal weight per flight. Lower is better."),
             color=slate,fontsize=9)
    fig.savefig(folder/"overview.png")
    plt.close(fig)
    flights = pd.read_csv(folder/"flights.csv", dtype={"flight":str})
    for mode in ["twr", "tdoa"]:
        fig, axes = plt.subplots(3,4,figsize=(14,10.2),dpi=130)
        fig.subplots_adjust(left=.06, right=.97, top=.875, bottom=.09, hspace=.52, wspace=.32)
        fig.text(.04,.951,mode.upper()+"   /   "+txt("全部航线的水平轨迹", "All flight paths, top view"),
                 fontsize=17, weight="bold")
        legend(fig,(.965,.98))
        for ax,row in zip(axes.flat,flights[flights["mode"]==mode].sort_values("flight").itertuples()):
            series(ax,src,row.flight)
            ax.set_title(row.flight+"   "+row.path+("   BAD" if row.flagged else ""),
                         color=orange if row.flagged else ink, fontsize=10)
            ax.tick_params(labelsize=8)
            ax.set_xlabel("")
            ax.set_ylabel("")
        fig.text(.04,.027,txt("X、Y 坐标单位为米。常规测距，每窗最多 630 次，种子 0。BAD 为原始数据标记。",
                               "X and Y in meters. Regular scenario, up to 630 calls, seed 0. BAD is the source flag."),color=slate)
        fig.savefig(folder/(mode+".png"))
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dest", type=Path, default=Path("results"))
    plot(p.parse_args().dest)
