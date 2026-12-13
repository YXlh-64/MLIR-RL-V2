#!/usr/bin/env python3
"""Plot saved benchmark speedups together on one shared logarithmic axis.

Each figure includes every benchmark or operation type and all five backends.
Failed/incomplete results remain N/A. No benchmarks are executed here.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import textwrap

# Plotting needs no BLAS thread pool, especially on restricted login nodes.
for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

HERE = Path(__file__).resolve().parent
CATEGORIES = {'single_operations': 'Single operations',
              'multi_operation_blocks': 'Multi-operation blocks', 'full_models': 'Full models'}
METHODS = [('mlir_baseline', 'MLIR baseline', '#666666'),
           ('mlir_rl', 'MLIR RL', '#0072B2'),
           ('torch_inductor', 'TorchInductor', '#D55E00'),
           ('torch_eager', 'PyTorch eager', '#009E73'),
           ('tensorflow_xla', 'TensorFlow XLA', '#CC79A7')]


def validated_speedup(row, trials):
    if int(row.get('valid_trials', 0)) != trials or row.get('correctness') != 'passed':
        return None
    raw = row.get('median_validated_speedup')
    result = float(raw) if raw else None
    return result if result is not None and math.isfinite(result) and result > 0 else None


def plot_grouped(groups, *, title, threads, trials, note=''):
    """Put all groups on one axes; bars extend from the common 1× baseline."""
    if not groups:
        raise ValueError('No groups to plot')
    footer_height = max(0.95, 0.55 + 0.19 * (1 + len(note.splitlines())))
    height = max(6.0, len(groups) * 0.9 + 1.7 + footer_height)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(17.5, height))
    fig.subplots_adjust(left=0.31, right=0.94, top=1 - 1.65 / height,
                        bottom=footer_height / height)
    ax.set_facecolor('#F5F7F9')
    finite = [value for _, values in groups for value in values.values() if value is not None]
    ax.set_xscale('log')
    ax.set_xlim(min([1.0] + finite) / 1.7, max([1.0] + finite) * 1.7)
    ax.axvline(1, color='#555555', linestyle='--', linewidth=1, zorder=2)
    for i, (_, values) in enumerate(groups):
        for j, (method, _, color) in enumerate(METHODS):
            position = i + (j - (len(METHODS) - 1) / 2) * 0.14
            speedup = values.get(method)
            if speedup is None:
                ax.text(0.01, position, 'N/A', transform=ax.get_yaxis_transform(),
                        va='center', fontsize=8, color=color)
            else:
                ax.barh(position, speedup - 1, left=1, height=0.12,
                        color=color, edgecolor='white', linewidth=0.3, zorder=3)
                ax.plot(speedup, position, marker='|', color=color, markersize=6, zorder=4)
                ax.annotate(f'{speedup:.3g}×', (speedup, position),
                            xytext=(4 if speedup >= 1 else -4, 0), textcoords='offset points',
                            ha='left' if speedup >= 1 else 'right', va='center', fontsize=8, color=color)
    ax.set_yticks(range(len(groups)),
                  [textwrap.fill(label, width=52, break_on_hyphens=False) for label, _ in groups],
                  fontsize=9)
    ax.set_ylim(len(groups) - 0.5, -0.5)
    ax.tick_params(axis='y', length=0, pad=10)
    ax.tick_params(axis='x', labelsize=9)
    ax.set_xlabel('Speedup over MLIR baseline (logarithmic scale)', labelpad=8)
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5), numticks=18))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}×'))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(axis='x', color='#D8DDE3', linewidth=0.6)
    ax.set_axisbelow(True)
    fig.suptitle(title, fontsize=18, fontweight='bold', y=1 - 0.15 / height)
    fig.text(0.5, 1 - 0.57 / height,
             f'{threads} CPUs available · {trials} validated trials · baseline = 1× · higher is faster',
             ha='center', fontsize=11, color='#555555')
    fig.text(0.5, 1 - 0.89 / height,
             'All groups share the same logarithmic speedup axis.',
             ha='center', fontsize=11, fontweight='bold', color='#333333')
    handles = [Patch(facecolor=color, label=label) for _, label, color in METHODS]
    fig.legend(handles=handles, loc='upper center',
               bbox_to_anchor=(0.5, 1 - 1.08 / height), ncol=len(METHODS), frameon=False)
    fig.text(0.31, 0.12 / height,
             'Bars extend from 1×; values below 1× are slower. N/A = failed, missing or incomplete.\n' + note,
             fontsize=9, color='#555555', va='bottom')
    return fig


def save_figure(fig, output, stem):
    path = output / (stem + '.png')
    fig.savefig(path, dpi=180, facecolor='white')
    print(path, flush=True)
    plt.close(fig)


def geometric_means(values, keys):
    """Use the same complete, correctness-valid benchmark subset for all backends."""
    common = [key for key in keys if all(values.get((key, method)) is not None
                                        for method, _, _ in METHODS)]
    means = {method: math.exp(math.fsum(math.log(values[key, method]) for key in common) / len(common))
             if common else None for method, _, _ in METHODS}
    return dict(selected=len(keys), common_valid=len(common), means=means)


def plot_category(rows, trials, output, category, threads, keys, samples, note, campaign_dir):
    lookup = {(r['dataset'], r['benchmark'], r['method']): r for r in rows}
    if len(lookup) != len(rows):
        raise ValueError('Duplicate benchmark/backend rows for the selected thread count')
    values = {(key, method): validated_speedup(lookup.get((*key, method), {}), trials)
              for key in keys for method, _, _ in METHODS}
    partial = []
    for key in keys:
        row = lookup.get((*key, 'mlir_rl'), {})
        if row.get('artifacts'):
            path = campaign_dir / row['artifacts'] / 'methods/mlir_rl/result.json'
            if path.is_file() and json.loads(path.read_text()).get('schedule_status') == 'partial':
                partial.append(key)
    partial_set = set(partial)
    fallback_note = (f'† {len(partial)} RL schedules include recorded fallbacks. Only output-validated results are plotted.'
                     if partial else '')
    context = '\n'.join(text.strip() for text in (note, fallback_note) if text.strip())
    labels = [Path(name).stem for _, name in keys]
    benchmark_groups = []
    for key, label in zip(keys, labels):
        if labels.count(label) > 1:
            label = key[0] + '/' + label
        benchmark_groups.append((label + (' †' if key in partial_set else ''),
                       {method: values[key, method] for method, _, _ in METHODS}))
    figure = plot_grouped(benchmark_groups, title=f'{CATEGORIES[category]} — execution speedups',
                          threads=threads, trials=trials, note=context)
    save_figure(figure, output, f'speedups_{category}')

    groups = {}
    for sample in samples:
        key = sample['dataset'], sample['benchmark']
        if sample['category'] == category and key in keys:
            for operation in sorted(set(json.loads(sample['operation_types']))):
                groups.setdefault(operation, []).append(key)
    summaries = {'All benchmarks': geometric_means(values, keys)}
    summaries.update({operation: geometric_means(values, group) for operation, group in sorted(groups.items())})
    operation_groups = [(f'{operation.removeprefix("linalg.")} '
                         f'({summaries[operation]["common_valid"]}/{summaries[operation]["selected"]})'
                         + (' †' if any(key in partial_set for key in groups[operation]) else ''),
                         summaries[operation]['means']) for operation in sorted(groups)]
    if operation_groups:
        figure = plot_grouped(operation_groups,
            title=f'{CATEGORIES[category]} — geometric mean speedups by operation type',
            threads=threads, trials=trials,
            note='Means use common validated benchmarks; parentheses show coverage.\n' + context)
        stem = ('speedups_by_operation_type' if category == 'single_operations'
                else f'speedups_by_operation_type_{category}')
        save_figure(figure, output, stem)
    lines = ['# Geometric mean speedups', '',
        f'{CATEGORIES[category]}; {threads} CPU threads; {trials} validated trials per result. Baseline = 1×.',
        'Each mean uses the same complete, correctness-valid benchmarks across all five backends.', '',
        '| Operation type | Common valid benchmarks | ' + ' | '.join(label for _, label, _ in METHODS) + ' |',
        '| --- | ---: | ' + ' | '.join('---:' for _ in METHODS) + ' |']
    for operation, summary in summaries.items():
        speeds = [f'{summary["means"][method]:.4f}×' if summary['means'][method] is not None else 'N/A'
                  for method, _, _ in METHODS]
        lines.append(f'| {operation} | {summary["common_valid"]}/{summary["selected"]} | ' + ' | '.join(speeds) + ' |')
    if context:
        lines.extend(['', context])
    lines.extend(f'- Partial RL schedule: `{dataset}/{benchmark}`' for dataset, benchmark in partial)
    path = output / f'geometric_means_{category}.md'
    path.write_text('\n'.join(lines) + '\n')
    print(path, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=HERE / 'results/execution')
    parser.add_argument('--output', type=Path, default=HERE / 'results/figures')
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--samples', type=Path, default=HERE / 'sampled_benchmarks.csv')
    parser.add_argument('--category', nargs='+', choices=CATEGORIES, default=list(CATEGORIES),
                        help='Categories to plot; all groups in each figure share one logarithmic axis')
    parser.add_argument('--note', default='', help='Measurement context printed below each figure')
    args = parser.parse_args()
    with args.samples.open(newline='') as stream:
        samples = list(csv.DictReader(stream))
    data = {}
    for category in args.category:
        folder = args.input / category
        with (folder / 'comparison.csv').open(newline='') as stream:
            rows = [r for r in csv.DictReader(stream) if int(r['threads']) == args.threads]
        if not rows:
            raise ValueError(f'No {args.threads}-thread results for {category}')
        campaign = json.loads((folder / 'campaign.json').read_text())
        trials = campaign['trials']
        keys = sorted({(r['dataset'], r['benchmark']) for r in rows} |
                      {(r['dataset'], r['benchmark']) for r in samples if r['category'] == category})
        note = ('Checkpoint: ' + Path(campaign['checkpoint']).name + '. ' if campaign.get('checkpoint') else '') + args.note
        data[category] = rows, trials, keys, note
    args.output.mkdir(parents=True, exist_ok=True)
    for category in args.category:
        rows, trials, keys, note = data[category]
        plot_category(rows, trials, args.output, category, args.threads, keys, samples, note,
                      args.input / category)
