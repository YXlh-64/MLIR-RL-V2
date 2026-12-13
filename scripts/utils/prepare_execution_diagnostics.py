#!/usr/bin/env python3
"""Stage recorded V6 baseline failures or retry remaining diagnostic failures.

This prepares source links, a subset manifest and a matching configuration.
It never launches an execution check, benchmark, training run or Slurm job.
Existing run membership, timings, checkpoints and dataset payloads are preserved.
"""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.utils.benchmark_data import digest, positive_execution_threads, prepare_dataset, write_json
from scripts.utils.benchmark_inputs import INPUT_PROTOCOL

FAILED_IDS = (
    'baryon_8_256__mlir_rl_v1_paper',
    'dibaryon_dibaryon_96__mlir_rl_v1_paper',
    'dibaryon_hexaquark_256__mlir_rl_v1_paper',
    'llama3_2_1b_block_2__ops_and_blocks',
    'llama3_2_1b_block_337__ops_and_blocks',
    'llama3_2_1b_block_512__ops_and_blocks',
)
INVENTORY_FIELDS = ('dataset', 'benchmark', 'operation_count', 'operation_types',
                    'operation_type_counts', 'category', 'split')


def prepare_diagnostics(source_run, output, *, execution_timeout=900, timeout=1200, repo=ROOT,
                        source_is_diagnostics=False):
    """Select failed members without importing a policy or changing the source run."""
    source_run, output, repo = Path(source_run).resolve(), Path(output).resolve(), Path(repo).resolve()
    if output.is_relative_to((repo / 'data').resolve()):
        raise ValueError('Diagnostic output must be outside data/')
    if output.exists():
        raise FileExistsError('Diagnostic output must be a fresh nonexistent directory; preserve existing artifacts')
    execution_timeout = positive_execution_threads(execution_timeout)
    timeout = positive_execution_threads(timeout)
    if timeout <= execution_timeout:
        raise ValueError('Whole-worker timeout must exceed execution_timeout_seconds')
    source_split = source_run if source_is_diagnostics else source_run / 'train'
    source_config = source_split / 'config.json'
    source_manifest = source_split / 'manifest.json'
    source_coverage = source_split / 'baselines/coverage.json'
    config = json.loads(source_config.read_text())
    if config.get('implementation') != 'rl_autoschedular_v6':
        raise ValueError('These recorded execution diagnostics require the matching V6 configuration')
    if source_is_diagnostics and (config.get('benchmark_input_protocol') != INPUT_PROTOCOL
            or positive_execution_threads(config.get('execution_threads', 1)) != 12):
        raise ValueError('Retry requires the same constrained input protocol and 12-core budget')
    manifest = json.loads(source_manifest.read_text())
    coverage = json.loads(source_coverage.read_text())
    entry_counts = Counter(entry['id'] for entry in manifest['entries'])
    coverage_counts = Counter(row['id'] for row in coverage)
    skipped = []
    selected_ids = FAILED_IDS
    if source_is_diagnostics:
        if not entry_counts or not set(entry_counts).issubset(FAILED_IDS):
            raise ValueError('Retry source must contain only the known diagnostic identities')
        if set(entry_counts) != set(coverage_counts) or any(
                entry_counts[identity] != 1 or coverage_counts[identity] != 1 for identity in entry_counts):
            raise ValueError('Every diagnostic identity must occur once in the manifest and coverage')
        for row in coverage:
            if row.get('status') == 'measured':
                timing = row.get('internal_ns')
                if isinstance(timing, bool) or not isinstance(timing, (int, float)) \
                        or not math.isfinite(timing) or timing <= 0:
                    raise ValueError(f"Measured diagnostic lacks a positive timing: {row['id']}")
                skipped.append(row['id'])
        selected_ids = tuple(identity for identity in FAILED_IDS
                             if identity in entry_counts and identity not in skipped)
        if not selected_ids:
            raise ValueError('No failed diagnostic cases remain to retry')
    elif any(entry_counts[identity] != 1 or coverage_counts[identity] != 1 for identity in FAILED_IDS):
        raise ValueError('All six known failed identities must occur once in the source manifest and coverage')
    entries = {entry['id']: entry for entry in manifest['entries'] if entry['id'] in selected_ids}
    failures = {row['id']: row for row in coverage if row['id'] in selected_ids}
    rows = []
    for identity in selected_ids:
        entry, failure = entries[identity], failures[identity]
        if failure.get('status') == 'measured':
            raise ValueError(f'Selected member is no longer a recorded failed benchmark: {identity}')
        if entry.get('split', 'train') != 'train':
            raise ValueError(f'Diagnostic member is outside the existing training membership: {identity}')
        if digest(entry['source']) != entry['sha256']:
            raise ValueError(f"Source changed since preparation: {entry['source']}")
        expected_source = (repo / 'data' / entry['dataset'] / entry['benchmark']).resolve()
        if expected_source != Path(entry['source']).resolve():
            raise ValueError(f'Diagnostic source differs from its dataset identity: {identity}')
        if f"{Path(entry['benchmark']).stem}__{entry['dataset']}" != identity:
            raise ValueError(f'Diagnostic identity differs from its original benchmark: {identity}')
        rows.append({field: entry.get(field, 'train') if field == 'split' else entry[field]
                     for field in INVENTORY_FIELDS})
    # Validate all source/protocol conditions before creating the new namespace.
    provenance = dict(diagnostic_only=True, previous_timings_reused=False,
        source_kind='diagnostics' if source_is_diagnostics else 'training_run',
        source_config_sha256=digest(source_config),
        source_manifest_sha256=digest(source_manifest), source_coverage_sha256=digest(source_coverage),
        source_members=len(manifest['entries']), selected_ids=list(selected_ids), skipped_measured_ids=skipped,
        categories=dict(Counter(entry['category'] for entry in entries.values())),
        original_failures=[dict(id=identity, status=failures[identity]['status'],
                                reason=failures[identity].get('reason')) for identity in selected_ids],
        input_protocol=INPUT_PROTOCOL, execution_threads=12, workers=1,
        execution_timeout_seconds=execution_timeout, benchmark_timeout_seconds=timeout,
        seed=config.get('seed'),
        scope=f'{len(selected_ids)} previous failures only; full train/eval membership is unchanged')
    provenance['source_diagnostics' if source_is_diagnostics else 'source_run'] = str(source_run)
    if not source_is_diagnostics:
        provenance['source_training_members'] = len(manifest['entries'])
    output.mkdir(parents=True)
    inventory = output / 'inventory.csv'
    with inventory.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=INVENTORY_FIELDS, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    overrides = dict(execution_timeout_seconds=execution_timeout,
                     benchmark_timeout_seconds=timeout, benchmark_input_protocol=INPUT_PROTOCOL)
    if source_is_diagnostics:
        overrides['profiling'] = 'compilation'
    prepare_dataset(inventory, output, source_config, repo=repo,
        evaluation_scope=f'diagnostic_only; {len(selected_ids)} previously failed training members',
        execution_threads=12, config_overrides=overrides)
    provenance.update(configuration_sha256=digest(output / 'config.json'),
        manifest_sha256=digest(output / 'manifest.json'), inventory_sha256=digest(inventory),
        sanity_command=['python', 'scripts/utils/check_execution.py', '--config', str(output / 'config.json'),
                        '--output', str(output / 'sanity')],
        baseline_command=['python', 'scripts/baseline/measure_baselines.py',
            '--manifest', str(output / 'manifest.json'), '--config', str(output / 'config.json'),
            '--workers', '1', '--timeout', str(timeout)])
    write_json(output / 'diagnostics.json', provenance)
    return provenance


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--source-run', type=Path, default=ROOT / 'results/v6_training')
    source.add_argument('--source-diagnostics', type=Path,
                        help='Prior diagnostic folder; stage only failures and enable phase resource accounting')
    parser.add_argument('--output', type=Path, required=True, help='Fresh diagnostic namespace outside data/')
    parser.add_argument('--execution-timeout', type=int, default=900, help='Inner JIT timeout in seconds')
    parser.add_argument('--timeout', type=int, default=1200, help='Whole-worker timeout in seconds')
    args = parser.parse_args(argv)
    source_is_diagnostics = args.source_diagnostics is not None
    provenance = prepare_diagnostics(args.source_diagnostics if source_is_diagnostics else args.source_run,
        args.output, execution_timeout=args.execution_timeout, timeout=args.timeout,
        source_is_diagnostics=source_is_diagnostics)
    print(json.dumps(provenance, indent=2))
    print(f'Prepared {len(provenance["selected_ids"])} cases only. '
          'No native execution, training, evaluation or job submission performed.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
