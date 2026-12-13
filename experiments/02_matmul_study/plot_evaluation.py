#!/usr/bin/env python3
"""Plot saved checkpoint-versus-oracle evaluation results; never execute benchmarks."""
import argparse
import csv
import importlib.util
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import tempfile

EXPERIMENT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('matmul_oracle_results', EXPERIMENT / 'oracle_benchmarks.py')
oracle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oracle)
LABELS = dict(mlir_rl='MLIR RL checkpoint', blis='BLIS', openblas='OpenBLAS')


def geomean(values):
    values = list(values)
    return math.exp(statistics.mean(math.log(value) for value in values)) if values else None


def load_results(folder):
    campaign = json.loads((folder / 'campaign.json').read_text())
    methods = campaign.get('methods', ['mlir_rl', 'blis', 'openblas'])
    if ('mlir_rl' not in methods or len(methods) < 2 or len(set(methods)) != len(methods)
            or any(method not in LABELS for method in methods)):
        raise ValueError('Expected a checkpoint and distinct supported oracle methods')
    if (campaign['timing_basis'] != 'host_latency_ns' or campaign['workers'] != 1
            or not isinstance(campaign['threads'], int) or campaign['threads'] < 1
            or not isinstance(campaign['trials'], int) or campaign['trials'] < 1):
        raise ValueError('Unsupported timing/resource configuration')
    cases = campaign['cases']
    if len({case['id'] for case in cases}) != len(cases):
        raise ValueError('Duplicate benchmark identities')
    rows = []
    for case in cases:
        saved = json.loads((folder / 'benchmarks' / case['id'] / 'evaluation.json').read_text())
        if saved.get('id', case['id']) != case['id'] or saved['fixture_sha256'] != case['inputs_sha256']:
            raise ValueError('Benchmark identity or input fixture differs from the campaign')
        combined = oracle.aggregate(saved['trials'], campaign['trials'], methods)
        if saved['status'] == 'valid':
            if combined['status'] != 'valid':
                raise ValueError('Valid benchmark has incomplete or invalid timings')
            for trial in saved['trials']:
                if (any(trial['output_checks'][method]['passed'] is not True for method in methods)
                        or any(trial['independent_reference'][method]['passed'] is not True
                               for method in methods if method != 'mlir_rl')
                        or any(trial['worker_status'].get(method) != 'measured'
                               for method in ['mlir_baseline', *methods])):
                    raise ValueError('Saved trial failed correctness or execution validation')
        for method in methods:
            if method == 'mlir_rl':
                continue
            ratios = ([trial['latencies_ns'][method] / trial['latencies_ns']['mlir_rl']
                       for trial in saved['trials']] if saved['status'] == 'valid' else [])
            rows.append(dict(id=case['id'], benchmark=saved['benchmark'], dataset=saved['dataset'],
                M=saved['M'], N=saved['N'], K=saved['K'], dtype=saved['dtype'], oracle=method,
                status=saved['status'], checkpoint_ns=combined['rl_ns'] if ratios else None,
                oracle_ns=combined[f'{method}_ns'] if ratios else None,
                oracle_over_checkpoint=statistics.median(ratios) if ratios else None,
                ratio_min=min(ratios) if ratios else None, ratio_max=max(ratios) if ratios else None,
                valid_trials=combined['valid_trials'], attempted_trials=combined['attempted_trials']))
    return rows, campaign


def load_schedule_results(folder):
    """Retain the historical schedule-inspection tool's checked result interface."""
    _, campaign = load_results(folder)
    methods = campaign.get('methods', ['mlir_rl', 'blis', 'openblas'])
    records, hashes = [], []
    for case in campaign['cases']:
        path = folder / 'benchmarks' / case['id'] / 'evaluation.json'
        saved = json.loads(path.read_text())
        record = dict(saved, **oracle.aggregate(saved['trials'], campaign['trials'], methods))
        record.update(status=saved['status'], included=saved['status'] == 'valid',
                      source_sha256=case['source_sha256'], scheduled_sha256=case['scheduled_sha256'])
        records.append(record)
        hashes.append(f"{case['id']} {oracle.digest(path)}\n")
    return records, campaign, hashlib.sha256(''.join(sorted(hashes)).encode()).hexdigest()


def make_figures(rows, campaign):
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'mlir-rl-matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter, LogLocator
    import numpy as np
    valid = [row for row in rows if row['status'] == 'valid']
    identities = list(dict.fromkeys(row['id'] for row in valid))
    methods = list(dict.fromkeys(row['oracle'] for row in valid))
    if not identities:
        raise ValueError('No common numerically valid evaluation results')
    lookup = {(row['id'], row['oracle']): row for row in valid}
    labels = [lookup[identity, methods[0]]['benchmark'] for identity in identities]
    positions = np.arange(len(identities))
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False})
    height = max(5, (len(identities) + 1) * .37)
    fig, ax = plt.subplots(figsize=(11.5, height), layout='constrained')
    series = ['mlir_rl', *methods]
    width = .8 / len(series)
    colors = dict(mlir_rl='#009E73', blis='#D55E00', openblas='#0072B2')
    for index, method in enumerate(series):
        values = [(lookup[identity, methods[0]]['checkpoint_ns'] if method == 'mlir_rl'
                   else lookup[identity, method]['oracle_ns']) / 1e6 for identity in identities]
        bars = ax.barh(positions + (index - (len(series) - 1) / 2) * width, values,
                       height=width * .9, color=colors[method], label=LABELS[method])
        ax.bar_label(bars, labels=[f'{value:.4g} ms' for value in values], padding=3, fontsize=7)
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set(xscale='log', xlabel='Evaluation latency (ms, logarithmic scale; lower is better)',
           title=f"Execution time · shorter is faster · {campaign['threads']} CPUs per benchmark")
    ax.margins(x=.12)
    ax.grid(axis='x', alpha=.2)
    ax.legend(frameon=False)
    yield 'checkpoint_vs_oracle_latency.png', fig

    fig, ax = plt.subplots(figsize=(11.5, height), layout='constrained')
    positions = np.arange(len(identities) + 1)
    width = .75 / len(methods)
    faster, slower = '#009E73', '#D55E00'
    for index, method in enumerate(methods):
        ratios = [lookup[identity, method]['oracle_over_checkpoint'] for identity in identities]
        ratios.append(geomean(ratios))
        ax.barh(positions + (index - (len(methods) - 1) / 2) * width,
                np.array(ratios) - 1, left=1, height=width * .85,
                color=[faster if value >= 1 else slower for value in ratios],
                hatch='' if index == 0 else '//', edgecolor='white', label=LABELS[method])
        for position, value in zip(positions, ratios):
            ax.annotate(f'{value:.3g}×',
                        (value, position + (index - (len(methods) - 1) / 2) * width),
                        xytext=(4 if value >= 1 else -4, 0), textcoords='offset points',
                        ha='left' if value >= 1 else 'right', va='center', fontsize=8)
    ax.set_yticks(positions, [*labels, 'Geometric mean'])
    ax.invert_yaxis()
    ax.set(xscale='log', xlabel='Oracle latency / checkpoint latency (paired trial ratio, logarithmic scale)',
           title=f"MLIR RL vs {', '.join(LABELS[method] for method in methods)} · >1 checkpoint faster · <1 oracle faster")
    values = [row['oracle_over_checkpoint'] for row in valid]
    ax.set_xlim(min(values) / 2.2, max(values) * 2)
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}×'))
    ax.axvline(1, color='0.25', linestyle='--', linewidth=1)
    ax.grid(axis='x', alpha=.2)
    handles = [Patch(color=faster, label='Checkpoint faster'), Patch(color=slower, label='Oracle faster')]
    if len(methods) > 1:
        handles += [Patch(facecolor='white', edgecolor='0.4', hatch='' if i == 0 else '//',
                          label=LABELS[method]) for i, method in enumerate(methods)]
    ax.legend(handles=handles, frameon=False)
    yield 'checkpoint_vs_oracle_gap.png', fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=EXPERIMENT / 'results/oracles/model_1200_threads12/measurements')
    parser.add_argument('--output', type=Path, default=EXPERIMENT / 'results/analysis/model_1200_threads12')
    args = parser.parse_args()
    folder, output = args.input.resolve(), args.output.resolve()
    if output.is_relative_to(folder) or folder.is_relative_to(output) or output.is_relative_to(EXPERIMENT.parents[1] / 'data'):
        parser.error('Use a separate output directory outside data/ and the measurement inputs')
    rows, campaign = load_results(folder)
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'evaluation_gap.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    figures = output / 'figures'
    figures.mkdir(exist_ok=True)
    for name, figure in make_figures(rows, campaign):
        figure.savefig(figures / name, dpi=300)
        import matplotlib.pyplot as plt
        plt.close(figure)
    valid = [row for row in rows if row['status'] == 'valid']
    count = len({row['id'] for row in valid})
    lines = [f"Numerically valid benchmarks: {count}/{len(campaign['cases'])}.", '']
    for method in dict.fromkeys(row['oracle'] for row in valid):
        ratios = [row['oracle_over_checkpoint'] for row in valid if row['oracle'] == method]
        mean = geomean(ratios)
        lines.append(f'- MLIR RL checkpoint over {LABELS[method]}: {mean:.6f}x')
    lines += ['', 'Gap = median paired trial oracle latency / checkpoint latency; '
              '>1 means the checkpoint is faster, <1 means the oracle is faster. '
              'The summary is the geometric mean of these per-benchmark ratios.', '',
              f"{campaign['threads']} allocated physical CPUs/maximum threads per benchmark; "
              f"{campaign['trials']} paired trials, {campaign['warmup']} warmups and {campaign['repeats']} timed calls. "
              'Methods use the same CPU pool; this does not imply identical per-thread binding or full CPU utilization.']
    (output / 'geometric_speedups.md').write_text('\n'.join(lines) + '\n')
    print(f'{count}/{len(campaign["cases"])} valid benchmarks; evaluation plots saved to {output}')


if __name__ == '__main__':
    main()
