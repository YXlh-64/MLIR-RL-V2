"""Training curves of rows blocks7 A, B, C, from their real training logs only.
(Superseded by plot_blocks7_all.py: rows A-D + training time. Kept for the A-C plots already made.)

Source, per row: /scratch/mh8826/fusion_runs/blocks7_<row>/logs/train/final_speedup
  one line per training episode = baseline time / time of the episode's final schedule
  (written by ppo.collect_trajectory), bench_count = 64 episodes per iteration.
Nothing is estimated or filled in: an incomplete last iteration (< 64 lines) is dropped,
and a row with no log is skipped.

Per iteration:
  - geometric-mean speedup of its 64 episodes
  - share of episodes faster than the baseline (speedup > 1)
Thin line = each iteration, thick line = 20-iteration moving average.

Usage (any Python with matplotlib, e.g. on the login node):
    python3 scripts/fusion_data/plot_blocks7.py [OUT_DIR]      (default /scratch/mh8826/fusion_runs/plots_blocks7)
Writes OUT_DIR/blocks7_curves.png and OUT_DIR/blocks7_per_iteration.csv (the plotted numbers).
"""

import csv
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = "/scratch/mh8826/fusion_runs"
ROWS = {  # row -> (label, color: categorical slots 1-3, fixed order)
    "A": ("A: v5 agent", "#257de0"),
    "B": ("B: fusion, producers[-1]", "#f47230"),
    "C": ("C: fusion, all producers", "#00b894"),
}
EPISODES_PER_ITER = 64
SMOOTH = 20
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def read_iterations(path):
    """[(geomean speedup, share faster than baseline)] per complete iteration."""
    with open(path) as f:
        values = [float(x) for x in f.read().split()]
    out = []
    for i in range(0, len(values) - EPISODES_PER_ITER + 1, EPISODES_PER_ITER):
        chunk = values[i:i + EPISODES_PER_ITER]
        positive = [v for v in chunk if v > 0]
        gm = math.exp(sum(math.log(v) for v in positive) / len(positive)) if positive else float("nan")
        out.append((gm, sum(v > 1 for v in chunk) / len(chunk)))
    return out, len(values)


def moving_average(xs, k, log=False):
    out = []
    for i in range(len(xs)):
        w = [x for x in xs[max(0, i - k + 1):i + 1] if not math.isnan(x)]
        if log:
            out.append(math.exp(sum(math.log(x) for x in w) / len(w)) if w else float("nan"))
        else:
            out.append(sum(w) / len(w) if w else float("nan"))
    return out


def main(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": "#cccccc"})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 4.8))
    rows_csv = []
    print(f"{'row':<4}{'episodes':>9}{'iterations':>11}{'geomean last 50 it.':>21}{'faster, last 50 it.':>21}")
    for row, (label, color) in ROWS.items():
        path = f"{RUNS}/blocks7_{row}/logs/train/final_speedup"
        if not os.path.exists(path):
            print(f"{row:<4} no log at {path}")
            continue
        its, n_episodes = read_iterations(path)
        if not its:
            print(f"{row:<4} {n_episodes} episodes, no complete iteration yet")
            continue
        x = list(range(1, len(its) + 1))
        gm = [g for g, _ in its]
        win = [100 * w for _, w in its]
        gm_s, win_s = moving_average(gm, SMOOTH, log=True), moving_average(win, SMOOTH)
        ax.plot(x, gm, color=color, linewidth=0.6, alpha=0.35)
        ax.plot(x, gm_s, color=color, linewidth=2, label=label)
        bx.plot(x, win, color=color, linewidth=0.6, alpha=0.35)
        bx.plot(x, win_s, color=color, linewidth=2, label=label)
        ax.annotate(f" {row} {gm_s[-1]:.2f}x", (x[-1], gm_s[-1]), color=TEXT, fontsize=8, va="center")
        bx.annotate(f" {row} {win_s[-1]:.0f}%", (x[-1], win_s[-1]), color=TEXT, fontsize=8, va="center")
        last_gm = math.exp(sum(math.log(g) for g in gm[-50:]) / len(gm[-50:]))
        print(f"{row:<4}{n_episodes:>9}{len(its):>11}{last_gm:>20.2f}x{sum(win[-50:]) / len(win[-50:]):>20.0f}%")
        rows_csv += [{"row": row, "iteration": i, "geomean_speedup": g, "pct_faster_than_baseline": w}
                     for i, g, w in zip(x, gm, win)]

    ax.set_yscale("log", base=2)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:g}x"))
    ax.axhline(1, color=TEXT2, linewidth=1, linestyle=(0, (3, 3)))
    ax.set_title(f"Geomean speedup over baseline per iteration ({SMOOTH}-it. average bold)", loc="left", fontsize=10)
    ax.set_ylabel("speedup (log scale, 1x = baseline)")
    bx.axhline(50, color=TEXT2, linewidth=1, linestyle=(0, (3, 3)))
    bx.set_ylim(0, 100)
    bx.set_title("Episodes faster than the baseline (%)", loc="left", fontsize=10)
    for a in (ax, bx):
        a.set_xlabel("training iteration (64 episodes each)")
        a.grid(color=GRID, linewidth=0.8)
        a.set_axisbelow(True)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        a.legend(frameon=False, loc="upper left", fontsize=8)
    fig.text(0.01, 0.01, f"Source: {RUNS}/blocks7_<row>/logs/train/final_speedup (incomplete last iteration dropped)",
             color=TEXT2, fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    png = os.path.join(out_dir, "blocks7_curves.png")
    fig.savefig(png, dpi=150)
    with open(os.path.join(out_dir, "blocks7_per_iteration.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["row", "iteration", "geomean_speedup", "pct_faster_than_baseline"])
        writer.writeheader()
        writer.writerows(rows_csv)
    print(f"-> {png}\n-> {os.path.join(out_dir, 'blocks7_per_iteration.csv')}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else f"{RUNS}/plots_blocks7")
