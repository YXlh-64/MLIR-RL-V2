#!/usr/bin/env python3
"""Stage inventory benchmarks or a predefined CSV training/evaluation split."""
import argparse
import csv
import io
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.utils.benchmark_data import (digest, inventory_entries, prepare_dataset,
    positive_execution_threads, write_json)


def prepare(selection, output, template, *, inventory, operation=None, categories=None,
            dry_run=False, execution_threads=None):
    selection, output, template = Path(selection).resolve(), Path(output).resolve(), Path(template).resolve()
    if output.is_relative_to((ROOT / 'data').resolve()):
        raise ValueError('Preparation output must be outside data/')
    config = json.loads(template.read_text())
    threads = positive_execution_threads(execution_threads if execution_threads is not None
                                         else config.get('execution_threads', 1))
    with selection.open(newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'dataset', 'benchmark', 'split'}.issubset(reader.fieldnames or []):
            raise ValueError('Required CSV columns: dataset,benchmark,split')
        rows = list(reader)
    identities = {(row['dataset'], row['benchmark']) for row in rows}
    catalog = {(e['dataset'], e['benchmark']): e for e in inventory_entries(
        inventory, identities=identities, operation=operation, categories=categories)}
    selected = {'train': [], 'eval': []}
    seen, signatures, hashes = set(), {}, {}
    fields = ['dataset', 'benchmark', 'operation_count', 'operation_types',
              'operation_type_counts', 'category'] + [key for key in ('M', 'N', 'K', 'split') if key in reader.fieldnames]
    for row in rows:
        split = row['split']
        if split not in selected:
            raise ValueError(f'Unknown split: {split!r}')
        identity = row['dataset'], row['benchmark']
        if identity in seen:
            raise ValueError(f'Duplicate CSV identity: {identity}')
        seen.add(identity)
        entry = catalog.get(identity)
        if entry is None:
            raise ValueError(f'CSV benchmark is outside the selected inventory/category/operation: {identity}')
        if hashes.get(entry['sha256'], split) != split:
            raise ValueError(f'Training/evaluation case overlap: {identity}')
        if json.loads(entry['operation_type_counts']) == {'linalg.matmul': 1}:
            # Source operand shapes and dtypes guard against duplicate MatMul cases.
            code = Path(entry['source']).read_text()
            main = re.search(r'func\.func\s+@main\((.*?)\)\s*->', code, re.S)
            types = re.findall(r'tensor<((?:\d+x)+)(f\d+|i\d+)>', main[1] if main else '')
            shapes = [tuple(int(d) for d in dims.rstrip('x').split('x')) for dims, _ in types]
            if all(key in row for key in ('M', 'N', 'K')):
                m, n, k = (int(row[key]) for key in ('M', 'N', 'K'))
                if min(m, n, k) <= 0 or shapes != [(m, k), (k, n), (m, n)]:
                    raise ValueError(f'CSV dimensions differ from the MatMul entry: {identity}')
            signature = tuple(shapes), tuple(dtype for _, dtype in types)
            if signatures.get(signature, split) != split:
                raise ValueError(f'Training/evaluation case overlap: {identity}')
            signatures[signature] = split
        hashes[entry['sha256']] = split
        selected[split].append({key: row[key] if key in row else entry[key] for key in fields})
    if not all(selected.values()):
        raise ValueError('Both train and eval splits must be nonempty')
    summary = dict(selection=str(selection), selection_sha256=digest(selection),
                   template=str(template), template_sha256=digest(template),
                   inventory=str(Path(inventory).resolve()), inventory_sha256=digest(inventory),
                   operation=operation, categories=sorted(categories) if categories else None,
                   execution_threads=threads,
                   counts={split: len(group) for split, group in selected.items()},
                   evaluation_scope='held_out; predefined CSV split')
    if dry_run:
        return summary
    saved = output / 'selection.json'
    if saved.exists() and json.loads(saved.read_text()) != summary:
        raise ValueError('Existing preparation differs; preserve its results and choose a new --output')
    for split, group in selected.items():
        inventory = output / f'{split}_inventory.csv'
        text = io.StringIO(newline='')
        writer = csv.DictWriter(text, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(group)
        if inventory.exists() and inventory.read_text() != text.getvalue():
            raise ValueError(f'Existing split inventory differs: {inventory}')
        inventory.parent.mkdir(parents=True, exist_ok=True)
        if not inventory.exists():
            with inventory.open('x') as stream:
                stream.write(text.getvalue())
        prepare_dataset(inventory, output / split, template, iterations=config['nb_iterations'],
            evaluation_scope=summary['evaluation_scope'],
            config_overrides={'eval_json_file': str(output / 'eval/baselines/train.json')},
            execution_threads=threads)
    write_json(saved, summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', type=Path, required=True)
    parser.add_argument('--template', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--csv', type=Path, help='Existing selection with dataset,benchmark,split columns')
    parser.add_argument('--category', nargs='+', choices=['single_operations', 'multi_operation_blocks'])
    parser.add_argument('--operation', help='Exact inventory operation type, e.g. linalg.matmul')
    parser.add_argument('--iterations', type=int, help='Override the template iteration count')
    parser.add_argument('--threads', type=positive_execution_threads,
                        help='Physical cores/OpenMP threads per benchmark (default: template, else 1)')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.iterations is not None and (args.iterations < 1 or args.csv):
        parser.error('--iterations must be positive; CSV preparation preserves the template iterations')
    if args.csv:
        summary = prepare(args.csv, args.output, args.template, inventory=args.inventory,
                          operation=args.operation, categories=args.category, dry_run=args.dry_run,
                          execution_threads=args.threads)
    else:
        template = json.loads(args.template.read_text())
        threads = positive_execution_threads(args.threads if args.threads is not None
                                             else template.get('execution_threads', 1))
        entries = inventory_entries(args.inventory, categories=args.category, operation=args.operation)
        summary = dict(counts={'selected': len(entries)}, output=str(args.output.resolve()),
                       execution_threads=threads)
        if not args.dry_run:
            prepare_dataset(args.inventory, args.output, args.template, iterations=args.iterations,
                            categories=args.category, operation=args.operation,
                            execution_threads=threads)
    print(json.dumps(summary, indent=2))
    print('Dry run: no files written.' if args.dry_run else
          'Prepared symlinks, manifests and configs; no timing or training performed.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
