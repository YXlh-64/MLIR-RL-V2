#!/usr/bin/env python3
"""Prepare the global V6 single-operation/block workflow without measuring timings."""
import argparse
from collections import Counter, defaultdict
import csv
import io
import json
import os
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.data.prepare_benchmarks import prepare
from scripts.utils.benchmark_data import digest, inventory_entries, write_json

CATEGORIES = ('single_operations', 'multi_operation_blocks')
DEFAULT_TEMPLATE = ROOT / 'config/v6/v6_training.json'
DEFAULT_RUN_ROOT = ROOT / 'results/v6_training'


def case_key(entry):
    if json.loads(entry['operation_type_counts']) == {'linalg.matmul': 1}:
        code = Path(entry['source']).read_text()
        main = re.search(r'func\.func\s+@main\((.*?)\)\s*->', code, re.S)
        types = re.findall(r'tensor<((?:\d+x)+)(f\d+|i\d+)>', main[1] if main else '')
        if not types:
            raise ValueError(f"Cannot identify MatMul input shapes: {entry['source']}")
        return 'matmul_shapes_dtype:' + repr(types)
    return 'content:' + entry['sha256']


def assign_splits(entries, pinned, *, seed, eval_ratio):
    """Keep duplicates together and preserve every available established assignment."""
    if not 0 < eval_ratio < 1:
        raise ValueError('eval_ratio must be between zero and one')
    groups, assigned = defaultdict(list), {}
    for entry in entries:
        key = entry['case_key']
        groups[key].append(entry)
        split = pinned.get((entry['dataset'], entry['benchmark']))
        if split is not None:
            if split not in ('train', 'eval'):
                raise ValueError(f'Invalid established split: {split}')
            if key in assigned and assigned[key] != split:
                raise ValueError(f'Conflicting established assignments for duplicate case {key}')
            assigned[key] = split
    strata = defaultdict(list)
    for key, group in sorted(groups.items()):
        if key not in assigned:
            stratum = tuple(sorted({(e['category'], tuple(sorted(json.loads(e['operation_types'])))) for e in group}))
            strata[stratum].append(key)
    rng = random.Random(seed)
    for stratum, keys in sorted(strata.items()):
        rng.shuffle(keys)
        n_eval = min(len(keys) - 1, max(1, round(len(keys) * eval_ratio))) if len(keys) > 1 else 0
        assigned.update({key: 'eval' if i < n_eval else 'train' for i, key in enumerate(keys)})
    return assigned


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', type=Path, default=ROOT / 'experiments/01_performance_diagnosis/benchmark_inventory.csv')
    parser.add_argument('--existing-split', type=Path, nargs='+', default=[ROOT / 'experiments/02_matmul_study/matmul_benchmarks.csv'])
    parser.add_argument('--template', type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument('--output', type=Path,
                        default=Path(os.environ.get('RUN_ROOT', DEFAULT_RUN_ROOT)))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--eval-ratio', type=float, default=.2)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to((ROOT / 'data').resolve()):
        raise ValueError('Output must be outside data/')
    entries = inventory_entries(args.inventory, categories=CATEGORIES)
    identities = {(e['dataset'], e['benchmark']) for e in entries}
    pinned = {}
    for path in args.existing_split:
        with path.open(newline='') as stream:
            for row in csv.DictReader(stream):
                identity = row['dataset'], row['benchmark']
                if identity not in identities:
                    raise ValueError(f'Established split case missing from inventory: {identity}')
                if identity in pinned and pinned[identity] != row['split']:
                    raise ValueError(f'Conflicting established assignments: {identity}')
                pinned[identity] = row['split']
    for entry in entries:
        entry['case_key'] = case_key(entry)
    assignment = assign_splits(entries, pinned, seed=args.seed, eval_ratio=args.eval_ratio)
    rows = [dict(dataset=e['dataset'], benchmark=e['benchmark'], split=assignment[e['case_key']])
            for e in sorted(entries, key=lambda e: (e['dataset'], e['benchmark']))]
    counts = Counter((row['split'], entry['category']) for row, entry in zip(
        rows, sorted(entries, key=lambda e: (e['dataset'], e['benchmark']))))
    if any(not counts[(split, category)] for split in ('train', 'eval') for category in CATEGORIES):
        raise ValueError('Both train and eval must contain single operations and blocks')
    provenance = dict(seed=args.seed, new_group_eval_ratio=args.eval_ratio,
        inventory_sha256=digest(args.inventory), template_sha256=digest(args.template),
        established_splits={str(p.resolve()): digest(p) for p in args.existing_split},
        pinned_identities=len(pinned), unique_case_groups=len(assignment),
        counts={split: {category: counts[(split, category)] for category in CATEGORIES}
                for split in ('train', 'eval')},
        note='Old timings are not read. Established split membership is preserved; new groups are stratified by category and operation types.')
    provenance_path = output / 'split_provenance.json'
    if provenance_path.exists() and json.loads(provenance_path.read_text()) != provenance:
        raise ValueError('Split/template changed; choose a fresh output directory')
    text = io.StringIO(newline='')
    writer = csv.DictWriter(text, fieldnames=['dataset', 'benchmark', 'split'], lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    selection = output / 'benchmarks.csv'
    if selection.exists() and selection.read_text() != text.getvalue():
        raise ValueError('Existing split differs; choose a fresh output directory')
    output.mkdir(parents=True, exist_ok=True)
    if not selection.exists():
        with selection.open('x') as stream:
            stream.write(text.getvalue())
    prepare(selection, output, args.template, inventory=args.inventory, categories=CATEGORIES)
    write_json(provenance_path, provenance)
    print(json.dumps(provenance, indent=2))
    print('Prepared membership and symlinks only; no baseline, policy or compiler executed.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
