"""Producer-keeping fixed-size blocks (fusion/blocks.py) from the new training models.

Runs in MLIR-ENV. Models: enabled in the control file (data/fusion_units/models.json)
with validation.json ok, read from data/fusion_units/raw/<model>_linalg.mlir.
The leakage guard is always on (config/fusion/eval_set.json). Real model inputs = the
last function arguments, with the shapes in raw/export_log.json; the other arguments
(lifted buffers) are weights, and ops computed only from weights are block inputs. Paths derive from
--size N: data/fusion_blocks<N>/ and results/fusion_blocks<N>_results/.

  build       blocks/<model>_block<N>_<k>.mlir + blocks/blocks_manifest.json (updated after
              every model; models already in it are skipped unless --force), then
              sampling_weights.json (model weight x occurrences; --normalise-per-model
              divides by the model's total occurrences). A failing model does not stop
              the others: it stays out of the manifest (retried next run) and goes to
              build_errors.json (overwritten every run).
  split       the units split (data/fusion_units/split.json, same val models as A'-D+)
              restricted to the blocks manifest; models without units go to train.
              --new-split: stratified split of the blocks models instead (split.split_models).
              -> data/fusion_blocks<N>/split.json, written once (--force to redo).
  bench-json  measured baselines {block: ns} -> results/fusion_blocks<N>_results/baselines/mlir/
              base_train.json and base_val.json. Failed baselines (<= 0) are left out and listed.

Usage (repo root):
    python scripts/fusion_data/build_blocks.py build [--size 7] [--only a,b] [--force] [--skip-pure-elementwise] [--normalise-per-model]
    python scripts/fusion_data/build_blocks.py split [--size 7] [--new-split] [--force]
    python scripts/fusion_data/build_blocks.py bench-json [--size 7] --times results/fusion_blocks7_results/baselines/mlir/all_blocks.json
"""

import argparse
import json
from pathlib import Path

from control import CONTROL, EVAL_SET, RAW, SPLIT, VALIDATION, enabled_models, load_control
from split import bench_json, split_models


def paths(size: int) -> dict[str, Path]:
    data = Path(f'data/fusion_blocks{size}')
    return {
        'data': data,
        'blocks': data / 'blocks',
        'manifest': data / 'blocks' / 'blocks_manifest.json',
        'weights': data / 'sampling_weights.json',
        'errors': data / 'build_errors.json',
        'split': data / 'split.json',
        'baselines': Path(f'results/fusion_blocks{size}_results/baselines/mlir'),
    }


def sampling_weights(manifest: dict, model_weights: dict[str, float], normalise: bool) -> dict[str, float]:
    """{block benchmark name: sampling weight}."""
    weights = {}
    for model, entry in manifest['models'].items():
        total = sum(b['weight'] for b in entry['blocks']) or 1
        for block in entry['blocks']:
            share = block['weight'] / total if normalise else block['weight']
            weights[block['file'][:-len('.mlir')]] = model_weights[model] * share
    return weights


def _share(n: int, d: int) -> str:
    return f'{n}/{d} ({100 * n / d:.0f}%)' if d else '0/0'


def build(args, p: dict[str, Path]) -> None:
    from rl_autoschedular_v6.fusion.blocks import BlockParams, build_blocks

    params = BlockParams(size=args.size, skip_pure_elementwise=args.skip_pure_elementwise, eval_set=str(EVAL_SET))
    validation = json.loads(VALIDATION.read_text())
    control = load_control(args.control)
    p['blocks'].mkdir(parents=True, exist_ok=True)
    manifest = json.loads(p['manifest'].read_text()) if p['manifest'].exists() else {'params': params.__dict__, 'models': {}}
    if manifest['params'] != params.__dict__:
        raise SystemExit(f'{p["manifest"]} was built with {manifest["params"]}, not {params.__dict__}')
    only = {x for x in args.only.split(',') if x}
    errors = []
    export_log = json.loads((RAW / 'export_log.json').read_text())

    for m in enabled_models(control):
        name = m['name']
        if (only and name not in only) or not validation.get(name, {}).get('ok'):
            continue
        if name in manifest['models'] and not args.force:
            print(f'[skip] {name} (in manifest)')
            continue
        leftovers = sorted(p['blocks'].glob(f'{name}_block{args.size}_*.mlir'))
        if leftovers:
            raise SystemExit(f'{name}: block files exist without a manifest entry (or --force): {leftovers[:3]}... '
                             'remove them yourself, then re-run')
        try:
            inputs = export_log[name]['inputs']   # KeyError -> build_errors.json
            entry = build_blocks(str(RAW / f'{name}_linalg.mlir'), str(p['blocks']), params, inputs)
        except Exception as e:   # one failing model must not stop the others
            errors.append({'model': name, 'error': type(e).__name__, 'message': str(e)[:2000]})
            print(f'[error] {name}: {type(e).__name__}: {str(e)[:300]}')
            continue
        manifest['models'][name] = entry
        p['manifest'].write_text(json.dumps(manifest, indent=1))
        n = len(entry['blocks'])
        print(f'[ok] {name}: {entry["seeds_reaching_size"]} seeds reach size -> {entry["distinct_signatures"]} signatures '
              f'-> {n} blocks, {len(entry["failed"])} failed, {entry["weight_only_ops"]} weight-only ops, skipped seeds {entry["skipped_seeds"]}, '
              f'multi-producer (non-init) {_share(entry["blocks_with_multi_producer_op"], n)}, '
              f'incl. init {_share(entry["blocks_with_multi_producer_op_incl_init"], n)}, '
              f'missing op names {entry["missing_op_names"]}')

    p['errors'].write_text(json.dumps(errors, indent=1))
    model_weights = {m['name']: m['weight'] for m in control['models']}
    weights = sampling_weights(manifest, model_weights, args.normalise_per_model)
    p['weights'].write_text(json.dumps(weights, indent=1))
    entries = manifest['models'].values()
    n = sum(len(e['blocks']) for e in entries)
    print(f'TOTAL: {len(manifest["models"])} models, {n} blocks of {args.size} ops, '
          f'multi-producer (non-init) {_share(sum(e["blocks_with_multi_producer_op"] for e in entries), n)}, '
          f'incl. init {_share(sum(e["blocks_with_multi_producer_op_incl_init"] for e in entries), n)}, '
          f'failed blocks {sum(len(e["failed"]) for e in entries)}, failed models this run {[e["model"] for e in errors]}')
    print(f'{p["weights"]}: {len(weights)} blocks (normalised per model: {args.normalise_per_model}); errors -> {p["errors"]}')


def split(args, p: dict[str, Path]) -> None:
    if p['split'].exists() and not args.force:
        raise SystemExit(f'{p["split"]} exists; the split is fixed once made (--force to redo)')
    models = sorted(json.loads(p['manifest'].read_text())['models'])
    if args.new_split:
        family = {m['name']: m['family'] for m in load_control(args.control)['models']}
        result = split_models(models, family, args.val_fraction, args.seed)
    else:
        units = json.loads(SPLIT.read_text())
        val = [m for m in models if m in units['val']]
        result = {'source': str(SPLIT), 'seed': units['seed'], 'val_fraction': units['val_fraction'],
                  'train': [m for m in models if m not in val], 'val': val,
                  'not_in_units_split': [m for m in models if m not in units['train'] + units['val']]}
    p['split'].write_text(json.dumps(result, indent=1))
    print(f'{p["split"]}: {len(result["train"])} train models, {len(result["val"])} val models: {result["val"]}'
          + (f'; not in the units split (-> train): {result["not_in_units_split"]}' if 'not_in_units_split' in result else ''))


def bench(args, p: dict[str, Path]) -> None:
    manifest = json.loads(p['manifest'].read_text())
    as_units = {'models': {m: {'units': e['blocks']} for m, e in manifest['models'].items()}}
    train, val, failed = bench_json(json.loads(args.times.read_text()), as_units, json.loads(p['split'].read_text()))
    p['baselines'].mkdir(parents=True, exist_ok=True)
    (p['baselines'] / 'base_train.json').write_text(json.dumps(train, indent=1))
    (p['baselines'] / 'base_val.json').write_text(json.dumps(val, indent=1))
    print(f'base_train.json: {len(train)} blocks, base_val.json: {len(val)} blocks, '
          f'left out (failed baseline): {len(failed)} {failed}')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='cmd', required=True)
    for cmd in ('build', 'split', 'bench-json'):
        s = sub.add_parser(cmd)
        s.add_argument('--size', type=int, default=7)
        s.add_argument('--control', type=Path, default=CONTROL)
        if cmd == 'build':
            s.add_argument('--only', default='', help='comma-separated model names')
            s.add_argument('--force', action='store_true', help='rebuild models already in the manifest')
            s.add_argument('--skip-pure-elementwise', action='store_true')
            s.add_argument('--normalise-per-model', action='store_true')
        elif cmd == 'split':
            s.add_argument('--new-split', action='store_true')
            s.add_argument('--val-fraction', type=float, default=0.2)
            s.add_argument('--seed', type=int, default=0)
            s.add_argument('--force', action='store_true')
        else:
            s.add_argument('--times', type=Path, required=True)
    args = parser.parse_args()
    p = paths(args.size)
    {'build': build, 'split': split, 'bench-json': bench}[args.cmd](args, p)


if __name__ == '__main__':
    main()
