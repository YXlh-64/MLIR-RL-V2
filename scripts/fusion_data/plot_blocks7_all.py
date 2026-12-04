"""Training curves AND training time of rows blocks7 A, B, C, D, E, E_rand, from their real logs only.

Rows (config/fusion/blocks7_<row>.json):
  A  v5 agent                       prefuse off, all producers off
  B  fusion, producers[-1]          prefuse on,  all producers off
  C  fusion, all producers          prefuse on,  all producers on
  D  all producers, no prefuse      prefuse off, all producers on
  E  learned producer subset       prefuse on,  learned_subset_tf = learned (added 2026-12-04)
  E_rand  random producer subset   prefuse on,  learned_subset_tf = random  (added 2026-12-04)
A row still training is plotted up to its last complete iteration.

Sources, per row (nothing is estimated or filled in; a row without logs is skipped):
  speedups : /scratch/mh8826/fusion_runs/blocks7_<row>/logs/train/final_speedup
             one line per episode (baseline time / time of the final schedule), 64 episodes per iteration;
             an incomplete last iteration is dropped.
  progress : the checkpoint files models/model_<N>.pt (saved every 50 iterations; model_1200.pt = finished);
             their modification time = when iteration N was done.
  start    : Slurm start time of the row's training job (job id from fusion_runs/blocks7_jobs.txt, via sacct);
             if sacct is not available, the time the run folder's `tags` file was written (train start).

Output (OUT_DIR, default /scratch/mh8826/fusion_runs/plots_blocks7):
  blocks7_all_curves.png     4 panels: geomean speedup / % episodes faster than baseline / iterations vs hours /
                             total training time per row (finished rows; a running row is shown as "so far")
  blocks7_all_per_iteration.csv   the plotted per-iteration numbers
  blocks7_timing.md               training time per row (also printed)

Usage (login node, repo root, any Python with matplotlib):
    python3 scripts/fusion_data/plot_blocks7_all.py [OUT_DIR]
"""

import csv
import datetime as dt
import math
import os
import re
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = "/scratch/mh8826/fusion_runs"
JOBS = f"{RUNS}/blocks7_jobs.txt"
ROWS = {  # row -> (label, color: categorical slots 1-6, fixed order; never reassigned)
    "A": ("A: v5 agent", "#257de0"),
    "B": ("B: prefuse, producers[-1]", "#f47230"),
    "C": ("C: prefuse + all producers", "#00b894"),
    "D": ("D: all producers, no prefuse", "#f2a600"),
    "E": ("E: prefuse + learned subset", "#8e44ad"),
    "E_rand": ("E_rand: prefuse + random subset", "#e84393"),
}
EPISODES_PER_ITER = 64
FINAL_ITER = 1200          # train.py: iterations 1..1199, then model_1200.pt
SMOOTH = 20
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def read_iterations(path):
    """[(geomean speedup, % episodes faster than baseline)] per complete iteration."""
    with open(path) as f:
        values = [float(x) for x in f.read().split()]
    out = []
    for i in range(0, len(values) - EPISODES_PER_ITER + 1, EPISODES_PER_ITER):
        chunk = values[i:i + EPISODES_PER_ITER]
        positive = [v for v in chunk if v > 0]
        gm = math.exp(sum(math.log(v) for v in positive) / len(positive)) if positive else float("nan")
        out.append((gm, 100 * sum(v > 1 for v in chunk) / len(chunk)))
    return out


def moving_average(xs, k, log=False):
    out = []
    for i in range(len(xs)):
        w = [x for x in xs[max(0, i - k + 1):i + 1] if not math.isnan(x)]
        if not w:
            out.append(float("nan"))
        elif log:
            out.append(math.exp(sum(math.log(x) for x in w) / len(w)))
        else:
            out.append(sum(w) / len(w))
    return out


def slurm_job(row):
    """(state, start, end) of the row's latest training job, or None."""
    if not os.path.exists(JOBS):
        return None
    ids = [line.split()[3] for line in open(JOBS) if len(line.split()) == 4 and line.split()[2] == f"train_blocks7_{row}"]
    if not ids:
        return None
    try:
        out = subprocess.run(["sacct", "-j", ids[-1], "-X", "-n", "-P", "-o", "State,Start,End"],
                             capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
    except (OSError, subprocess.TimeoutExpired):
        return None
    if not out:
        return None
    state, start, end = out[0].split("|")

    def parse(t):
        try:
            return dt.datetime.fromisoformat(t)
        except ValueError:
            return None
    return state.split()[0], parse(start), parse(end)


def checkpoints(run):
    """[(iteration, datetime)] of models/model_<N>.pt, sorted."""
    models = os.path.join(run, "models")
    found = []
    for name in os.listdir(models) if os.path.isdir(models) else []:
        m = re.fullmatch(r"model_(\d+)\.pt", name)
        if m:
            found.append((int(m.group(1)), dt.datetime.fromtimestamp(os.path.getmtime(os.path.join(models, name)))))
    return sorted(found)


def timing(row, run, n_iters):
    """Training-time facts for one row (dict for the table) + the progress points (hours, iteration)."""
    ckpts = checkpoints(run)
    job = slurm_job(row)
    state, start, end = job if job else ("?", None, None)
    if start is None and os.path.exists(os.path.join(run, "tags")):
        start = dt.datetime.fromtimestamp(os.path.getmtime(os.path.join(run, "tags")))
    finished = bool(ckpts) and ckpts[-1][0] >= FINAL_ITER
    now = dt.datetime.now()
    stop = ckpts[-1][1] if finished else (end if end else now)
    elapsed_h = (stop - start).total_seconds() / 3600 if start else float("nan")
    recent = ckpts[-4:]
    pace = ((recent[-1][1] - recent[0][1]).total_seconds() / 60 / (recent[-1][0] - recent[0][0]) * 50
            if len(recent) >= 2 else float("nan"))
    left = FINAL_ITER - n_iters - 1 if not finished else 0
    eta = now + dt.timedelta(minutes=pace / 50 * left) if (left > 0 and not math.isnan(pace) and state == "RUNNING") else None
    points = [(0.0, 0)] + [((t - start).total_seconds() / 3600, it) for it, t in ckpts] if start else []
    return {
        "row": row, "slurm state": state,
        "start": start.strftime("%Y-%m-%d %H:%M") if start else "-",
        "end": ckpts[-1][1].strftime("%Y-%m-%d %H:%M") if finished else "-",
        "iterations": n_iters,
        "training time (h)": f"{elapsed_h:.1f}" + ("" if finished else " so far"),
        "_hours": elapsed_h, "_finished": finished,
        "min / 50 it. (recent)": f"{pace:.0f}" if not math.isnan(pace) else "-",
        "estimated end": eta.strftime("%Y-%m-%d %H:%M") if eta else "-",
    }, points


def place_end_labels(axis, labels, min_gap=0.05):
    """Write `labels` [(x, y, text)] at the line ends, pushed apart vertically so they never overlap."""
    to_axes = axis.transAxes.inverted()
    items = sorted((to_axes.transform(axis.transData.transform((x, y)))[1], x, text) for x, y, text in labels)
    placed = []
    for ya, x, text in items:
        ya = max(ya, placed[-1][0] + min_gap) if placed else ya
        placed.append((ya, x, text))
    trans = matplotlib.transforms.blended_transform_factory(axis.transData, axis.transAxes)
    for ya, x, text in placed:
        axis.annotate(text, (x, ya), xycoords=trans, color=TEXT, fontsize=8, va="center")


def main(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": "#cccccc"})
    fig, ((ax, bx), (cx, dx)) = plt.subplots(2, 2, figsize=(15, 9.5))
    per_iter, table = [], []
    ends = {"ax": [], "bx": [], "cx": []}
    for row, (label, color) in ROWS.items():
        run = f"{RUNS}/blocks7_{row}"
        path = f"{run}/logs/train/final_speedup"
        if not os.path.exists(path):
            print(f"{row}: no log yet at {path} (skipped)")
            continue
        its = read_iterations(path)
        if not its:
            print(f"{row}: no complete iteration yet (skipped)")
            continue
        x = list(range(1, len(its) + 1))
        gm = [g for g, _ in its]
        win = [w for _, w in its]
        gm_s, win_s = moving_average(gm, SMOOTH, log=True), moving_average(win, SMOOTH)
        for a, key, raw, smooth, fmt in ((ax, "ax", gm, gm_s, "{:.2f}x"), (bx, "bx", win, win_s, "{:.0f}%")):
            a.plot(x, raw, color=color, linewidth=0.6, alpha=0.3)
            a.plot(x, smooth, color=color, linewidth=2, label=label)
            ends[key].append((x[-1], smooth[-1], f" {row} " + fmt.format(smooth[-1])))
        facts, points = timing(row, run, len(its))
        table.append(facts)
        if points:
            hours, iters = zip(*points)
            cx.plot(hours, iters, color=color, linewidth=2, marker="o", markersize=3, label=label)
            ends["cx"].append((hours[-1], iters[-1], f" {row} {iters[-1]}"))
        per_iter += [{"row": row, "iteration": i, "geomean_speedup": g, "pct_faster_than_baseline": w}
                     for i, g, w in zip(x, gm, win)]

    ax.set_yscale("log", base=2)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:g}x"))
    ax.axhline(1, color=TEXT2, linewidth=1, linestyle=(0, (3, 3)))
    ax.set_title(f"Geomean speedup over baseline ({SMOOTH}-it. average bold)", loc="left", fontsize=10)
    ax.set_ylabel("speedup (log scale, 1x = baseline)")
    bx.axhline(50, color=TEXT2, linewidth=1, linestyle=(0, (3, 3)))
    bx.set_ylim(0, 100)
    bx.set_title("Episodes faster than the baseline (%)", loc="left", fontsize=10)
    for a in (ax, bx):
        a.set_xlabel("training iteration (64 episodes each)")
    cx.axhline(FINAL_ITER, color=TEXT2, linewidth=1, linestyle=(0, (3, 3)))
    cx.set_title("Training progress over time (checkpoints)", loc="left", fontsize=10)
    cx.set_xlabel("hours since the training job started")
    cx.set_ylabel("iterations done")
    cx.set_ylim(0, FINAL_ITER * 1.08)
    for a, key, where in ((ax, "ax", "lower right"), (bx, "bx", "lower right"), (cx, "cx", "lower right")):
        a.grid(color=GRID, linewidth=0.8)
        a.set_axisbelow(True)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        a.legend(frameon=False, loc=where, fontsize=8)
        a.margins(x=0.08)
    fig.canvas.draw()   # final limits, so labels are placed where the lines end
    for a, key in ((ax, "ax"), (bx, "bx")):   # progress panel: lines end together, the legend names them
        place_end_labels(a, ends[key])

    # Panel 4: total training time per row (Slurm start -> model_1200.pt), one bar per row, row color
    timed = [t for t in table if not math.isnan(t["_hours"])]
    y = list(range(len(timed)))
    dx.barh(y, [t["_hours"] for t in timed], height=0.6, color=[ROWS[t["row"]][1] for t in timed])
    for yi, t in zip(y, timed):
        dx.text(t["_hours"], yi, f"  {t['_hours']:.1f} h" + ("" if t["_finished"] else " so far")
                + f"  ({t['iterations']} it.)", va="center", fontsize=8, color=TEXT)
    dx.set_yticks(y, [ROWS[t["row"]][0] for t in timed])
    dx.invert_yaxis()
    dx.set_xlim(0, max([t["_hours"] for t in timed] + [1]) * 1.35)
    dx.set_xlabel("hours (Slurm job start -> final checkpoint model_1200.pt)")
    dx.set_title("Total training time per row (same resources: 64 cores, 8 x 8)", loc="left", fontsize=10)
    dx.grid(axis="x", color=GRID, linewidth=0.8)
    dx.set_axisbelow(True)
    for side in ("top", "right"):
        dx.spines[side].set_visible(False)
    fig.text(0.01, 0.01, f"Sources: {RUNS}/blocks7_<row>/logs/train/final_speedup, models/model_<N>.pt times, "
             "Slurm job start (sacct). Incomplete last iteration dropped.", color=TEXT2, fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    png = os.path.join(out_dir, "blocks7_all_curves.png")
    fig.savefig(png, dpi=150)

    with open(os.path.join(out_dir, "blocks7_all_per_iteration.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["row", "iteration", "geomean_speedup", "pct_faster_than_baseline"])
        writer.writeheader()
        writer.writerows(per_iter)
    if table:
        cols = [c for c in table[0] if not c.startswith("_")]
        md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        md += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in table]
        text = (f"Training time of the blocks7 rows (written {dt.datetime.now():%Y-%m-%d %H:%M}; "
                "start = Slurm job start, end = time of model_1200.pt)\n\n" + "\n".join(md) + "\n")
        with open(os.path.join(out_dir, "blocks7_timing.md"), "w") as f:
            f.write(text)
        print(text)
    print(f"-> {png}\n-> {out_dir}/blocks7_all_per_iteration.csv\n-> {out_dir}/blocks7_timing.md")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else f"{RUNS}/plots_blocks7")
