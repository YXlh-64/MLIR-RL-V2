#!/usr/bin/env python3
"""Evaluate complete inventory programs with the existing checked checkpoint runner."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.utils.benchmark_data import digest, positive_execution_threads, write_json
from scripts.utils.benchmark_resources import memory_budget

GIB = 1024**3
DEFAULT_INVENTORY = ROOT / 'experiments/01_performance_diagnosis/benchmark_inventory.csv'
TENSOR = re.compile(rb'tensor<((?:\d+x)*)(bf16|f16|f32|f64|i1|i8|i16|i32|i64)>')


def tensor_bytes(match):
    width = 2 if match[2] == b'bf16' else max(1, int(match[2][1:]) // 8)
    return math.prod(int(d) for d in match[1].split(b'x') if d) * width


def scan_source(path, chunk_bytes=4 * 1024**2):
    """Hash and inspect large inline constants without loading the program into RAM.

    Tensor syntax volume counts repeated type mentions; it is not live memory.
    Keep bounded overlap for cross-chunk tokens and reject unusually long types.
    """
    sha = hashlib.sha256()
    tail = header = b''
    offset = last_end = total = largest = 0
    missing = False
    with Path(path).open('rb') as stream:
        while chunk := stream.read(chunk_bytes):
            sha.update(chunk)
            header += chunk[:max(0, 256 * 1024 - len(header))]
            text = tail + chunk
            start = offset - len(tail)
            missing |= b'__elided__' in text
            for match in TENSOR.finditer(text):
                end = start + match.end()
                if end > last_end:
                    size = tensor_bytes(match)
                    total += size
                    largest = max(largest, size)
                    last_end = end
            pending = text.rfind(b'tensor<')
            if pending >= 0 and b'>' not in text[pending:]:
                if len(text) - pending > 65536:
                    raise ValueError(f'Tensor type exceeds the bounded scanner limit: {path}')
                tail = text[min(pending, max(0, len(text) - 1024)):]
            else:
                tail = text[-1024:]
            offset += len(chunk)
    signature = re.search(rb'func\.func\s+(?:public\s+)?@[^\s(]+\((.*?)\)\s*->', header, re.S)
    if signature is None:
        raise ValueError(f'Cannot inspect a public tensor entry within the source header: {path}')
    return dict(sha256=sha.hexdigest(), source_bytes=offset,
        static_tensor_syntax_bytes=total, largest_static_tensor_bytes=largest,
        input_bytes=sum(tensor_bytes(m) for m in TENSOR.finditer(signature[1])),
        missing_weights=missing)


def build_manifest(inventory, *, repo=ROOT):
    """Keep every full program, including unsupported exports, in its original form."""
    inventory = Path(inventory).resolve()
    entries, seen = [], set()
    with inventory.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        if row['category'] != 'full_models':
            continue
        dataset, name = row['dataset'], row['benchmark']
        if dataset not in ('full_models', 'mlir_rl_v1_paper', 'ops_and_blocks') \
                or Path(name).name != name or Path(name).suffix != '.mlir':
            raise ValueError(f'Invalid full-model inventory path: {dataset}/{name}')
        identity = f'{Path(name).stem}__{dataset}'
        if identity in seen:
            raise ValueError(f'Duplicate full-model identity: {identity}')
        seen.add(identity)
        source = (Path(repo) / 'data' / dataset / name).resolve(strict=True)
        scan = scan_source(source)
        # Deliberately conservative admission heuristic, not a measured peak or
        # a bound on arbitrary compiler expansion. Include internal tensors and
        # source copies, unlike the extracted-operation input-only estimator.
        estimate = 16 * GIB + max(32 * scan['source_bytes'],
            4 * scan['static_tensor_syntax_bytes']) + 8 * scan['input_bytes']
        entries.append(dict(row, id=identity, source=str(source), **scan,
                            estimated_memory_bytes=estimate))
    if not entries:
        raise ValueError('Inventory contains no full-model programs')
    return dict(schema_version=1, inventory=str(inventory), inventory_sha256=digest(inventory),
        inventory_rows=len(entries), entries=entries,
        sampling='all_full_model_inventory_rows; no extraction or silent exclusions',
        evaluation_scope='full_program_transfer; source models are not independently held out '
                         'from extracted training operations',
        memory_estimate='16 GiB + max(32*source_bytes, 4*static_tensor_syntax_bytes) + '
                        '8*input_bytes; conservative heuristic, not measured peak memory')


def save_geomean(output):
    summary = output / 'evaluation/summary.json'
    if not summary.is_file():
        return
    lines = []
    for label, result in json.loads(summary.read_text()).get('checkpoints', {}).items():
        value = result.get('common_geomean_speedup')
        speedup = f'{value:.6f}x' if value is not None else 'unavailable'
        lines.append(f'{label}: {speedup}; {result["valid"]}/{result["attempted"]} valid full models.\n')
    (output / 'geometric_mean.md').write_text(''.join(lines))


def main(argv=None):
    run_root = Path(os.getenv('RUN_ROOT', ROOT / 'results/v6_training')).resolve()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=run_root / 'train/config.json')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--inventory', type=Path, default=DEFAULT_INVENTORY)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--threads', type=positive_execution_threads, default=12)
    parser.add_argument('--timeout', type=positive_execution_threads, default=10800,
                        help='Seconds per isolated preparation, scheduling or measurement worker')
    parser.add_argument('--memory-gib', type=positive_execution_threads)
    parser.add_argument('--max-source-mib', type=positive_execution_threads, default=16384)
    parser.add_argument('--retry-failed', action='store_true')
    parser.add_argument('--dry-run', action='store_true', help='Read-only static scan; no checkpoint inference')
    args = parser.parse_args(argv)
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text())
    if config.get('implementation') not in ('rl_autoschedular_v5', 'rl_autoschedular_v6'):
        raise ValueError('Full-model evaluation requires a matching standalone V5 or V6 policy config')
    checkpoint = args.checkpoint or Path(config['results_dir']) / 'models' / f'model_{config["nb_iterations"]}.pt'
    checkpoint = checkpoint.resolve()
    output = (args.output or run_root / 'full_models' / checkpoint.stem).resolve()
    if output.is_relative_to((ROOT / 'data').resolve()):
        raise ValueError('Full-model output must be outside data/')
    if not args.dry_run and not checkpoint.is_file():
        raise ValueError(f'Checkpoint does not exist: {checkpoint}')
    manifest = build_manifest(args.inventory, repo=ROOT)
    largest = max(e['estimated_memory_bytes'] for e in manifest['entries'])
    print(json.dumps(dict(full_models=len(manifest['entries']), threads=args.threads, workers=1,
        checkpoint=str(checkpoint), checkpoint_present=checkpoint.is_file(),
        known_missing_weight_exports=sum(e['missing_weights'] for e in manifest['entries']),
        largest_estimated_memory_gib=round(largest / GIB, 2),
        memory_estimate=manifest['memory_estimate'], output=str(output), dry_run=args.dry_run), indent=2), flush=True)
    if args.dry_run:
        return 0
    budget = memory_budget()
    if args.memory_gib is not None:
        requested_budget = memory_budget(args.memory_gib)
        if requested_budget > budget:
            raise ValueError('--memory-gib exceeds the actual allocation RAM budget')
        budget = requested_budget
    if largest > budget:
        raise ValueError('Full-model estimate exceeds the allocation RAM budget; increase --mem '
                         '(and any explicit --memory-gib cap) before running')
    path = output / 'manifest.json'
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError('Existing manifest differs; preserve its results and choose another --output')
    write_json(path, manifest)
    command = ['--manifest', str(path), '--checkpoint', str(checkpoint), '--config', str(config_path),
        '--output', str(output / 'evaluation'), '--threads', str(args.threads), '--workers', '1',
        '--timeout', str(args.timeout), '--max-source-mib', str(args.max_source_mib)]
    if args.memory_gib is not None:
        command.extend(['--memory-gib', str(args.memory_gib)])
    if args.retry_failed:
        command.append('--retry-failed')
    from scripts.eval.evaluate_benchmarks import main as evaluate
    status = evaluate(command)
    save_geomean(output)
    return status


if __name__ == '__main__':
    raise SystemExit(main())
