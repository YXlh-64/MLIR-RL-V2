"""Per-model bars of the blocks7 full-model evaluation: one panel per model (resnet50, bert, ...), and in each
panel one pair of bars per agent: raw models (blue) and pre-fused models (orange). A last panel shows the
geometric mean over the common set (models with a result in every version that has results so far).

Same data as plot_eval_blocks7.py (it reuses its `collect`): only real measured times, speedup over the RAW
baseline (no fusion), works while the eval jobs are still running (unfinished models: "pending").
Marks under a missing bar: "fail" (no time: crashed or did not compile), "pending" (not finished yet).
A bar whose program gave different outputs from the raw model is hatched and labelled WRONG.
Models whose file has no weights get a weak output check: "(weak check)" in the panel title.

Usage (login node, repo root):
    source scripts/analysis/gap1/env.sh                       # matplotlib
    python3 scripts/fusion_data/plot_eval_blocks7_bars.py     # latest /scratch/mh8826/fusion_runs/eval_blocks7/<timestamp>
    python3 scripts/fusion_data/plot_eval_blocks7_bars.py /scratch/mh8826/fusion_runs/eval_blocks7/<timestamp>
Writes <folder>/results_blocks7_per_model.png.
"""

import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_eval_blocks7 import GRID, SURFACE, TEXT, TEXT2, VERSION_COLOR, collect, gmean, latest_eval_dir

VERSIONS = ("raw", "prefused")
ROW_NAME = {"A": "A", "B": "B", "C": "C", "D": "D", "E": "E", "E_rand": "E\nrand", "v5": "v5\nref."}


def main(out):
    agents, models, labels, sp, status, checks, started, common = collect(out)
    rows = list(dict.fromkeys(a[1] for a in agents))            # agents.tsv order
    label_of = {(a[1], a[2]): a[0] for a in agents}
    weak = {m for m in models if any(checks[l].get(m) == "weak" for l in labels)}

    panels = models + ["__geomean__"]
    ncols = 5
    nrows = math.ceil(len(panels) / ncols)
    plt.rcParams.update({"font.size": 8, "text.color": TEXT, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": "#cccccc"})
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.3 * ncols, 2.9 * nrows), sharey=True, facecolor=SURFACE)
    axes = axes.flatten()
    values = [v for v in sp.values() if v]
    lo = min(values + [0.5]) / 1.6
    hi = max(values + [2.0]) * 1.9
    width = 0.38

    for ax, panel in zip(axes, panels):
        for i, row in enumerate(rows):
            for k, version in enumerate(VERSIONS):
                x = i + (k - 0.5) * width
                label = label_of.get((row, version))
                if label is None:
                    continue
                if panel == "__geomean__":
                    v = gmean([sp[label, m] for m in common]) if label in started else float("nan")
                    v = None if math.isnan(v) else v
                    state, wrong = ("done" if v else "pending"), False
                else:
                    v, state = sp[label, panel], status[label, panel]
                    wrong = checks[label].get(panel) == "WRONG"
                if v:
                    ax.bar(x, v, width=width - 0.04, bottom=0, color=VERSION_COLOR[version],
                           hatch="////" if wrong else None, edgecolor=SURFACE if not wrong else TEXT, linewidth=0.5)
                    ax.text(x, v * 1.08, f"{v:.2f}" + ("\nWRONG" if wrong else ""), ha="center", va="bottom",
                            fontsize=6.5, color=TEXT, rotation=90 if not wrong else 0)
                else:
                    ax.text(x, lo * 1.15, "fail" if state == "failed" else "pending", ha="center", va="bottom",
                            fontsize=6.5, color=TEXT2, rotation=90)
        ax.set_yscale("log", base=2)
        ax.set_ylim(lo, hi)
        ax.axhline(1, color=TEXT2, linewidth=1, linestyle=(0, (3, 3)))
        ax.set_xticks(range(len(rows)), [ROW_NAME.get(r, r) for r in rows])
        ax.set_xlim(-0.65, len(rows) - 0.35)
        ax.tick_params(axis="x", length=0)
        if panel == "__geomean__":
            title = f"geomean ({len(common)} common models)"
        else:
            title = panel.replace("_linalg", "") + (" (weak check)" if panel in weak else "")
        ax.set_title(title, loc="left", fontsize=9, fontweight="bold" if panel == "__geomean__" else "normal")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in axes[len(panels):]:
        ax.set_visible(False)
    for ax in axes[::ncols]:
        ax.set_ylabel("speedup over raw baseline")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:g}x"))

    handles = [matplotlib.patches.Patch(color=VERSION_COLOR[v], label=f"{v} models") for v in VERSIONS]
    fig.legend(handles=handles, loc="upper right", frameon=False, ncol=2, fontsize=9)
    fig.suptitle("Full-model evaluation per model: speedup over the raw baseline (1x dashed; log scale)",
                 x=0.01, ha="left", fontsize=11)
    fig.text(0.01, 0.005, f"{out}  |  fail = no time (crash / did not compile); pending = not finished yet; "
             "hatched + WRONG = outputs differ from the raw model; v5 ref. = v5_model_1200 (reference checkpoint)",
             color=TEXT2, fontsize=7)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    png = os.path.join(out, "results_blocks7_per_model.png")
    fig.savefig(png, dpi=150)
    print(f"-> {png}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else latest_eval_dir())
