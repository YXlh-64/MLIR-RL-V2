"""Plot the full-model evaluation of the blocks7 agents (raw vs pre-fused), at any time, on the login node.

Works while the eval jobs are still running: a model that has finished is read from its job's temporary
folder (/scratch/mh8826/fusion_runs/.eval_tmp_<jobid>_*/<model>.result.json); when a job is done, its final
file (<eval dir>/<row>_<version>.json) is used. Models not finished yet are shown as "pending".
Only real measured times are used. Speedup = raw baseline time (no fusion) / evaluated time.

Output check (fusion/output_check.py, <row>_<version>_output_check/<model>.json): a speedup whose program
gave different outputs from the raw model is marked WRONG; "(w)" = weak check (model file has no weights).

Usage (login node, repo root):
    source scripts/analysis/gap1/env.sh                  # matplotlib
    python3 scripts/fusion_data/plot_eval_blocks7.py     # latest /scratch/mh8826/fusion_runs/eval_blocks7/<timestamp>
    python3 scripts/fusion_data/plot_eval_blocks7.py /scratch/mh8826/fusion_runs/eval_blocks7/<timestamp>
Writes in that folder: results_blocks7.png, results_blocks7.md, results_blocks7.csv (and prints the table).
"""

import csv
import glob
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

RUNS = "/scratch/mh8826/fusion_runs"
JOBS = f"{RUNS}/blocks7_jobs.txt"
TEXT, TEXT2, SURFACE, GRID = "#191919", "#666666", "#ffffff", "#e6e6e6"
BLUE, RED, MID, NONE = "#1b64be", "#c43b3c", "#efefef", "#d9d9d9"      # heatmap: diverging blue <-> gray <-> red
VERSION_COLOR = {"raw": "#257de0", "prefused": "#f47230"}                # bars: categorical slots 1, 2


def gmean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float("nan")


def latest_eval_dir():
    dirs = sorted(glob.glob(f"{RUNS}/eval_blocks7/*/agents.tsv"))
    if not dirs:
        sys.exit(f"no eval folder with agents.tsv under {RUNS}/eval_blocks7/")
    return os.path.dirname(dirs[-1])


def job_ids():
    """{label: latest eval job id} from blocks7_jobs.txt (lines '<date> <time> eval_<label> <id>')."""
    ids = {}
    if os.path.exists(JOBS):
        for line in open(JOBS):
            parts = line.split()
            if len(parts) == 4 and parts[2].startswith("eval_"):
                ids[parts[2][len("eval_"):]] = parts[3]
    return ids


def first(v):
    return v[0] if isinstance(v, list) and v else v


def failed_in_log(job_id):
    """Models the running job already reported as FAIL (logs/fd_eval_full_<jobid>.out: '[time] FAIL  <model> ...')."""
    log = f"logs/fd_eval_full_{job_id}.out"
    if not job_id or not os.path.exists(log):
        return set()
    return {line.split()[2] for line in open(log) if len(line.split()) > 2 and line.split()[1] == "FAIL"}


def read_times(res, job_id):
    """({model: ns or None}, finished?) from the final file, else from the running job's temp folder."""
    if os.path.exists(res):
        return {m: first(t) for m, t in json.load(open(res)).items()}, True
    times = {}
    for f in glob.glob(f"{RUNS}/.eval_tmp_{job_id}_*/*.result.json") if job_id else []:
        for m, t in json.load(open(f)).items():
            times[m] = first(t)
    return times, False


def read_checks(res):
    """{model: 'ok' | 'weak' | 'WRONG' | 'error'}."""
    found = {}
    for f in glob.glob(res[:-len(".json")] + "_output_check/*.json"):
        r = json.load(open(f))
        if r.get("allclose") is None:
            found[r["bench"]] = "error"
        else:
            found[r["bench"]] = ("weak" if r.get("elided_weights") else "ok") if r["allclose"] else "WRONG"
    return found


def collect(out):
    """Everything the plots need, from the eval folder `out` (shared with plot_eval_blocks7_bars.py).
    Returns (agents, models, labels, sp, status, checks, started, common); agents = [(label, row, version, ...)]."""
    ids = job_ids()
    agents = []   # (label, row, version, baseline, times, finished, checks)
    for line in open(os.path.join(out, "agents.tsv")):
        label, cfg, _, step, res = line.rstrip("\n").split("\t")
        row, version = label.rsplit("_", 1)   # E_rand_raw -> (E_rand, raw)
        base = json.load(open(json.load(open(cfg))["eval_json_file"]))
        times, finished = read_times(res, ids.get(label))
        crashed = set() if finished else failed_in_log(ids.get(label))
        for m in crashed:
            times.setdefault(m, None)   # crashed in a running job: failed, not pending
        agents.append((label, row, version, base, times, finished, read_checks(res)))
    models = sorted(agents[0][3])
    labels = [a[0] for a in agents]

    # status per (label, model): speedup, or 'failed' (job finished, no time), or 'pending'
    sp, status = {}, {}
    for label, _, _, base, times, finished, _ in agents:
        for m in models:
            t = times.get(m)
            if t and t > 0:
                sp[label, m], status[label, m] = base[m] / t, "done"
            else:
                sp[label, m] = None
                status[label, m] = "failed" if (finished or m in times) else "pending"
    checks = {a[0]: a[6] for a in agents}
    # common set: models with a speedup in every version that has produced at least one result
    started = [l for l in labels if any(sp[l, m] for m in models)]
    common = [m for m in models if started and all(sp[l, m] for l in started)]
    return agents, models, labels, sp, status, checks, started, common


def main(out):
    agents, models, labels, sp, status, checks, started, common = collect(out)

    def cell(label, m):
        if status[label, m] != "done":
            return status[label, m]
        mark = {"ok": "", "weak": " (w)", "WRONG": " WRONG", "error": " (check err)"}.get(checks[label].get(m), " (unchecked)")
        return f"{sp[label, m]:.2f}x{mark}"

    summary = []
    for label, row, version, *_ in agents:
        done = [sp[label, m] for m in models if sp[label, m]]
        right = [sp[label, m] for m in models if sp[label, m] and checks[label].get(m) in ("ok", "weak")]
        summary.append(dict(
            label=label, row=row, version=version, done=len(done),
            failed=sum(status[label, m] == "failed" for m in models),
            pending=sum(status[label, m] == "pending" for m in models),
            wrong=sum(checks[label].get(m) == "WRONG" for m in models if sp[label, m]),
            gmean=gmean(done), gmean_common=gmean([sp[label, m] for m in common]), gmean_right=gmean(right)))

    # ---- table (md + csv + terminal)
    lines = [f"# Full-model evaluation, blocks7 agents (speedup over the raw baseline, higher is better)\n",
             f"Folder: {out}  |  common set = models with a result in every version that has results so far "
             f"({len(started)} versions): {len(common)} / {len(models)}"
             + (f" ({', '.join(m.replace('_linalg', '') for m in common)})" if common else "") + "\n",
             "| agent | version | done | failed | pending | WRONG outputs | geomean (done) | geomean (common set) "
             "| geomean (right outputs only) |", "|---|---|---|---|---|---|---|---|---|"]
    fmt = lambda v: "-" if math.isnan(v) else f"{v:.2f}x"
    for s in summary:
        lines.append(f"| {s['row']} | {s['version']} | {s['done']} | {s['failed']} | {s['pending']} | {s['wrong']} | "
                     f"{fmt(s['gmean'])} | {fmt(s['gmean_common'])} | {fmt(s['gmean_right'])} |")
    lines += ["", "(w) = weak output check (weights not in the model file); pending = not finished yet.", "",
              "| model | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
    lines += [f"| {m.replace('_linalg', '')} | " + " | ".join(cell(l, m) for l in labels) + " |" for m in models]
    text = "\n".join(lines) + "\n"
    open(os.path.join(out, "results_blocks7.md"), "w").write(text)
    with open(os.path.join(out, "results_blocks7.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "agent_version", "status", "speedup", "output_check"])
        for l in labels:
            for m in models:
                w.writerow([m, l, status[l, m], f"{sp[l, m]:.4f}" if sp[l, m] else "", checks[l].get(m, "")])
    print(text)

    # ---- figure: left = heatmap per model, right = geomean per agent, raw vs pre-fused
    plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": "#cccccc"})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(15, 0.45 * len(models) + 2.4),
                                 gridspec_kw={"width_ratios": [len(labels) * 1.15, 4.5]}, facecolor=SURFACE)
    vals = [[math.log2(sp[l, m]) if sp[l, m] else float("nan") for l in labels] for m in models]
    lim = max([abs(v) for r in vals for v in r if not math.isnan(v)] + [1.0])
    cmap = LinearSegmentedColormap.from_list("div", [RED, MID, BLUE])
    cmap.set_bad(NONE)
    ax.imshow(vals, cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for i, m in enumerate(models):
        for j, l in enumerate(labels):
            s = sp[l, m]
            if s:
                txt = f"{s:.2f}x" + ("\nWRONG" if checks[l].get(m) == "WRONG" else "")
                dark = abs(math.log2(s)) > 0.6 * lim
                color = SURFACE if dark else TEXT
            else:
                txt, color = status[l, m], TEXT2
            ax.text(j, i, txt, ha="center", va="center", fontsize=8, color=color)
    ax.set_xticks(range(len(labels)), [l.replace("_", "\n") for l in labels])
    ax.set_yticks(range(len(models)), [m.replace("_linalg", "") for m in models])
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xticks([x - 0.5 for x in range(1, len(labels))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(models))], minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.set_title("Speedup over the raw baseline per model (blue = faster, red = slower, gray = failed / pending)",
                 loc="left", fontsize=10, pad=34)

    rows = list(dict.fromkeys(s["row"] for s in summary))   # order of agents.tsv
    use_common = len(common) > 0
    key = "gmean_common" if use_common else "gmean"
    width = 0.38
    for k, version in enumerate(("raw", "prefused")):
        ys, xs = [], []
        for i, r in enumerate(rows):
            s = next((s for s in summary if s["row"] == r and s["version"] == version), None)
            if s and not math.isnan(s[key]):
                ys.append(i + (k - 0.5) * width)
                xs.append(s[key])
        bx.barh(ys, xs, height=width - 0.04, color=VERSION_COLOR[version], label=version)
        for y, x in zip(ys, xs):
            bx.text(x, y, f"  {x:.2f}x", va="center", fontsize=8, color=TEXT)
    for i, r in enumerate(rows):
        if all(math.isnan(s[key]) for s in summary if s["row"] == r):
            bx.text(0.02, i, "no finished model yet", va="center", fontsize=8, color=TEXT2,
                    transform=matplotlib.transforms.blended_transform_factory(bx.transAxes, bx.transData))
    bx.set_yticks(range(len(rows)), [f"agent {r}" for r in rows])
    bx.set_ylim(len(rows) - 0.4, -0.6)   # one band per agent, A on top
    bx.axvline(1, color=TEXT2, linewidth=1, linestyle=(0, (3, 3)))
    bx.set_xlabel("geometric-mean speedup (1x = raw baseline)")
    bx.set_title(f"Geomean, raw vs pre-fused models\n({'the ' + str(len(common)) + ' models with a result in every version so far' if use_common else 'models finished so far, per version'})",
                 loc="left", fontsize=10)
    bx.legend(frameon=False, loc="lower right", fontsize=8)
    for side in ("top", "right"):
        bx.spines[side].set_visible(False)
    bx.grid(axis="x", color=GRID)
    bx.set_axisbelow(True)
    top = max([s[key] for s in summary if not math.isnan(s[key])] + [1.0])
    bx.set_xlim(0, top * 1.3)
    fig.tight_layout()
    png = os.path.join(out, "results_blocks7.png")
    fig.savefig(png, dpi=150)
    print(f"-> {png}\n-> {out}/results_blocks7.md\n-> {out}/results_blocks7.csv")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else latest_eval_dir())
