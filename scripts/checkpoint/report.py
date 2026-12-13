#!/usr/bin/env python3
"""Report paired checkpoint speedups by operation type and benchmark.

Only correctness-valid, finite, positive speedups shared by every checkpoint
enter geometric means. Missing and failed measurements remain visible in CSVs
and plots. This command reads saved measurements; it runs no benchmarks.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.utils.benchmark_metrics import (operation_type_summary, comparison_summary,
                                             valid_speedup as _valid)
from scripts.utils.benchmark_data import digest, write_json


def _csv(path, columns, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def _plots(output, entries, labels, rows, groups):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    colors = ['#1f77b4', '#ff7f0e']
    offsets = [(i - (len(labels) - 1) / 2) * 0.8 / len(labels)
               for i in range(len(labels))]
    types = list(groups)
    fig, axis = plt.subplots(figsize=(max(9, len(types) * 1.65), 5.5))
    finite = [c['common_geomean_speedup'] for g in groups.values()
              for c in g['checkpoints'].values() if c['common_geomean_speedup'] is not None]
    floor = min([1.0] + finite) / 1.6
    for j, label in enumerate(labels):
        for i, operation in enumerate(types):
            value = groups[operation]['checkpoints'][label]['common_geomean_speedup']
            position = i + offsets[j]
            color = colors[j % len(colors)]
            if value is None:
                axis.text(position, floor * 1.15, 'N/A', ha='center', fontsize=8, color=color)
            else:
                axis.bar(position, value, width=0.75 / len(labels), color=color,
                         label=label if i == 0 else None)
                axis.annotate(f'{value:.2f}×', (position, value), xytext=(0, 4),
                              textcoords='offset points', ha='center', fontsize=8)
    # Explicit handles preserve both checkpoint labels even if every bar is N/A.
    from matplotlib.patches import Patch
    handles = [Patch(color=colors[j % len(colors)], label=label) for j, label in enumerate(labels)]
    axis.legend(handles=handles)
    axis.set_yscale('log')
    axis.set_ylim(floor, max([1.0] + finite) * 1.8)
    axis.axhline(1, color='black', linestyle='--', linewidth=1)
    axis.set_xticks(range(len(types)), [operation.removeprefix('linalg.') +
        f'\npaired {len(groups[operation]["common_valid_benchmarks"])}/'
        f'{groups[operation]["attempted_benchmarks"]}' for operation in types],
        rotation=20, ha='right')
    axis.set_ylabel('Geometric mean speedup (log scale)')
    axis.set_title('Checkpoint comparison on common valid benchmarks')
    axis.grid(axis='y', alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / 'operation_type_speedups.png', dpi=160)
    plt.close(fig)

    indexed = {(row['checkpoint'], row['benchmark']): row for row in rows}
    fig, axis = plt.subplots(figsize=(16, max(5, len(entries) * 0.45)))
    for j, label in enumerate(labels):
        for i, entry in enumerate(entries):
            row = indexed[label, entry['id']]
            position = i + offsets[j]
            color = colors[j % len(colors)]
            if _valid(row):
                axis.barh(position, row['speedup'], height=0.75 / len(labels), color=color)
            else:
                status = row['status'] if row['status'] != 'valid' else 'invalid speedup'
                axis.plot(1, position, marker='x', color=color)
                axis.annotate(status, (1, position), xytext=(5, 0),
                              textcoords='offset points', fontsize=6, va='center', color=color)
    axis.set_xscale('log')
    axis.axvline(1, color='black', linestyle='--', linewidth=1)
    axis.set_yticks(range(len(entries)), [entry['id'] for entry in entries], fontsize=7)
    axis.invert_yaxis()
    axis.legend(handles=handles)
    axis.set_xlabel('Speedup over unoptimized MLIR (log scale); crosses denote excluded measurements')
    axis.set_title('Individual benchmarks; both checkpoints use the same row order')
    axis.grid(axis='x', alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / 'per_benchmark_speedups.png', dpi=160)
    plt.close(fig)


PROTOCOL_FIELDS = ('measurement_protocol', 'timing_basis', 'inventory_sha256', 'cpu_model',
    'threads', 'seed', 'warmup', 'repeats', 'trials', 'correctness_cases', 'rtol', 'atol',
    'reference_level', 'executor_implementation', 'preprocess', 'runner_sha256', 'backend_sha256',
    'executor_sources', 'compiler', 'workers')


def load_campaigns(evaluations):
    """Merge saved measurements after checking protocol, labels and fixture hashes."""
    directories = [Path(evaluations)] if isinstance(evaluations, (str, Path)) else list(map(Path, evaluations))
    if not directories:
        raise ValueError('At least one evaluation is required')
    records, campaigns, labels, seen, fixtures = [], [], [], set(), {}
    common = None
    for directory in directories:
        campaign = json.loads((directory / 'campaign.json').read_text())
        if len(directories) > 1 and any(field not in campaign for field in PROTOCOL_FIELDS):
            raise ValueError('Evaluation protocol metadata is incomplete; cannot merge campaigns')
        protocol = {key: campaign.get(key) for key in PROTOCOL_FIELDS}
        if common is not None and protocol != common:
            raise ValueError('Evaluation protocols, hardware, inventory or runner sources differ')
        common = protocol
        campaigns.append(campaign)
        current = [checkpoint['label'] for checkpoint in campaign['checkpoints']]
        if not current or any(label in labels for label in current) or len(set(current)) != len(current):
            raise ValueError('Checkpoint labels must be nonempty and unique across campaigns')
        labels.extend(current)
        for row in json.loads((directory / 'evaluations.json').read_text()):
            if row['checkpoint'] not in current:
                raise ValueError('Record outside the selected checkpoints')
            key = row['checkpoint'], row['benchmark']
            if key in seen:
                raise ValueError(f'Duplicate checkpoint/benchmark record: {key}')
            seen.add(key)
            fixture = row.get('fixture_sha256')
            if fixture and row['benchmark'] in fixtures and fixture != fixtures[row['benchmark']]:
                raise ValueError('Checkpoints were evaluated with different input fixture hashes')
            if fixture:
                fixtures[row['benchmark']] = fixture
            records.append(row)
    combined = dict(campaigns[0], checkpoints=[p for campaign in campaigns for p in campaign['checkpoints']])
    return directories, campaigns, combined, records


def build_report(evaluation, manifest_path, output):
    """Validate a saved campaign and write coverage, timing CSVs and PNG plots."""
    manifest_path, output = map(Path, (manifest_path, output))
    directories, campaigns, campaign, rows = load_campaigns(evaluation)
    if output.resolve().is_relative_to((ROOT / 'data').resolve()):
        raise ValueError('Report output must be outside data/')
    manifest = json.loads(manifest_path.read_text())
    if any(c.get('manifest_sha256') != digest(manifest_path) for c in campaigns):
        raise ValueError('Selected manifest digest differs from the evaluation campaign')
    if campaign.get('inventory_sha256') != manifest.get('inventory_sha256'):
        raise ValueError('Selected inventory digest differs from the evaluation campaign')
    labels = [checkpoint['label'] for checkpoint in campaign['checkpoints']]
    entries = manifest['entries']
    if not labels or len(set(labels)) != len(labels):
        raise ValueError('Checkpoint labels must be nonempty and unique')
    ids = {entry['id'] for entry in entries}
    if not entries or len(ids) != len(entries):
        raise ValueError('Manifest benchmarks must be nonempty and unique')
    # Campaign ``trials`` is a configured count; row ``trials`` contains the
    # actual measurement records and is not a protocol metadata field.
    protocol_fields = ('measurement_protocol', 'timing_basis', 'cpu_model', 'threads', 'seed',
                       'warmup', 'repeats', 'rtol', 'atol', 'correctness_cases',
                       'reference_level', 'inventory_sha256', 'manifest_sha256')
    seen, fixtures = {}, {}
    for row in rows:
        key = row['checkpoint'], row['benchmark']
        if key in seen:
            raise ValueError(f'Duplicate checkpoint/benchmark record: {key}')
        if key[0] not in labels or key[1] not in ids:
            raise ValueError(f'Record outside the selected checkpoints or manifest: {key}')
        for field in protocol_fields:
            if field in row and field in campaign and row[field] != campaign[field]:
                raise ValueError(f'Evaluation protocol or CPU hardware mismatch: {field}')
        fixture = row.get('fixture_sha256')
        if fixture and key[1] in fixtures and fixture != fixtures[key[1]]:
            raise ValueError(f'Different input fixture hashes for {key[1]}')
        if fixture:
            fixtures[key[1]] = fixture
        seen[key] = dict(row)
    grid = [seen.get((label, entry['id']), dict(checkpoint=label, benchmark=entry['id'],
                 status='missing', speedup=None)) for entry in entries for label in labels]
    global_summary = comparison_summary([dict(row, speedup=row['speedup'] if _valid(row) else None)
                                         for row in grid])
    for label in labels:
        own = [row for row in rows if row['checkpoint'] == label]
        valid = sum(_valid(row) for row in own)
        global_summary['checkpoints'][label].update(attempted=len(own), valid=valid,
            failed=len(own) - valid, missing=len(entries) - len(own))
    groups = operation_type_summary(rows, entries, labels)
    summary = {'global': global_summary, 'operation_types': groups,
               'evaluation_scope': manifest.get('evaluation_scope'), 'protocol': campaign,
               'evaluations': [str(p.resolve()) for p in directories], 'manifest': str(manifest_path.resolve())}
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'summary.json', summary)
    operation_rows = [dict(operation_type=operation, checkpoint=label,
        selected=group['attempted_benchmarks'], common_valid=len(group['common_valid_benchmarks']),
        **group['checkpoints'][label]) for operation, group in groups.items() for label in labels]
    _csv(output / 'operation_type_speedups.csv', ['operation_type', 'checkpoint', 'selected',
         'common_valid', 'attempted', 'valid', 'failed', 'missing', 'common_geomean_speedup',
         'common_regressions'], operation_rows)
    entry_map = {entry['id']: entry for entry in entries}
    common = set(global_summary['common_valid_benchmarks'])
    benchmark_rows = []
    for row in grid:
        entry = entry_map[row['benchmark']]
        result = dict(row, dataset=entry['dataset'], operation_types=entry['operation_types'],
                      common_valid=row['benchmark'] in common, valid_speedup=_valid(row))
        for key, value in result.items():
            if isinstance(value, float) and not math.isfinite(value):
                result[key] = None
        benchmark_rows.append(result)
    _csv(output / 'per_benchmark_speedups.csv', ['checkpoint', 'benchmark', 'dataset',
         'operation_types', 'status', 'reason', 'speedup', 'baseline_ns', 'candidate_ns',
         'valid_trials', 'attempted_trials', 'common_valid', 'valid_speedup',
         'fixture_sha256', 'measurement_protocol', 'timing_basis', 'threads', 'cpu_model'], benchmark_rows)
    _plots(output, entries, labels, grid, groups)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', '--evaluations', nargs='+', type=Path, required=True,
                        dest='evaluations', help='Saved evaluation directories')
    parser.add_argument('--manifest', type=Path,
                        help='With a manifest, write summary, CSVs and plots into --output')
    parser.add_argument('--output', type=Path, required=True,
                        help='Report directory with --manifest; otherwise a summary JSON file')
    args = parser.parse_args()
    if args.output.resolve().is_relative_to((ROOT / 'data').resolve()):
        parser.error('Report output must be outside data/')
    if args.manifest:
        summary = build_report(args.evaluations, args.manifest, args.output)['global']
    else:
        directories, campaigns, campaign, rows = load_campaigns(args.evaluations)
        summary = comparison_summary(rows, labels=[p['label'] for p in campaign['checkpoints']])
        summary.update(protocol=campaign, sources=[str(p.resolve()) for p in directories])
        write_json(args.output, summary)
    print(f'Common valid benchmarks: {len(summary["common_valid_benchmarks"])}')
    print(args.output)
    return 0


if __name__ == '__main__':
    sys.exit(main())
