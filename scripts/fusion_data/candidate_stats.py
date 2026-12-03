"""Phase 0 of learned producer-subset TF: how many candidate producers does each consumer have? Read-only.

For every op of every block (initial op states from Env, i.e. what the agent sees before any action), on the
blocks7 data, prefused as rows B/C/E train on (--no-prefuse: as rows A/D). The candidates are built by
`fusion/learned_subset.build_candidates` (the code the agent uses), with no K cap and init included:
  raw        distinct Linalg producers (operand = the smallest operand index that reads it)
  multi_use  excluded: the producer's result has a user other than this consumer (hard constraint)
  pool       raw minus multi_use (= the candidates before the linked rule)
  greedy     candidates after the greedy operand-order linked rule (learned_subset linked_rule 'greedy_operand')
  drop       candidates after the alternative rule 'drop_linked' (both members of a linked pair dropped)
  data       greedy candidates that are not init edges (include_init_candidates = false)
Each candidate has its edge class (fusion/rules.py): green, init, red, epilogue, partial, halo, shuffle, ...

TF-eligible = TiledFusion.is_allowed on the op's initial state under the loaded config (blocks7_C: the op has
a producer). It is the denominator of every share and histogram; "all ops" is a secondary line.
(The step-0 action mask is not used: the `order` of the blocks7 configs allows only Interchange at step 0,
so TF is never in that mask; TF becomes available at step 1 exactly when is_allowed holds.)

Groups: all; train = blocks listed in base_train.json (baseline measured); val = blocks of the val models
(split.json); no_baseline = blocks of train models missing from base_train.json; and each model.
Counts are per block FILE (training samples files uniformly), not weighted by blocks_manifest occurrences.

Usage (cluster repo root, MLIR-ENV + AstDumper, like smoke_multi_tf.py):
    CONFIG_FILE_PATH=config/fusion/blocks7_C.json python scripts/fusion_data/candidate_stats.py \
        --out /scratch/mh8826/fusion_runs/candidate_stats/blocks7_prefused.json [--limit N] [--no-prefuse]
"""

import argparse
import glob
import json
import os
import time
from collections import Counter

K_COVERAGE = range(1, 9)
NO_CAP = 16          # learned_subset.MAX_K: no K cap for the statistics


def model_of(bench_name: str) -> str:
    return bench_name.rsplit('_block7_', 1)[0]


def consumer_record(state, bench, users, greedy_params, drop_params, build) -> dict:
    greedy = build(state.operation_features, state.operation_tag, bench, greedy_params, users)
    drop = build(state.operation_features, state.operation_tag, bench, drop_params, users)
    classes = [c.edge_class for c in greedy.candidates]
    primary = state.operation_features.producers[-1][0] if state.operation_features.producers else None
    return {
        'bench': state.bench_name,
        'op': state.operation_tag,
        'tf_eligible': None,                                  # filled by the caller
        'raw': greedy.raw,
        'pool': greedy.pool,
        'greedy': len(greedy.candidates),
        'drop': len(drop.candidates),
        'data': sum(c != 'init' for c in classes),
        'linked_pairs': greedy.linked_pairs,
        'candidate_classes': classes,
        'multi_use_classes': list(greedy.excluded['multi_use']),
        'linked_classes': list(greedy.excluded['linked']),
        'primary_multi_use': primary in bench.operations and bool(users.get(primary, set()) - {state.operation_tag}),
        'loop_tokens': sum(len(c.features.nested_loops) for c in greedy.candidates),
    }


def summarize(records: list[dict]) -> dict:
    elig = [r for r in records if r['tf_eligible']]
    n = len(elig)

    def hist(key, rows):
        return {str(k): v for k, v in sorted(Counter(r[key] for r in rows).items())}

    def classes(key, rows):
        return dict(Counter(c for r in rows for c in r[key]).most_common())

    def share(pred, rows):
        return round(sum(map(pred, rows)) / len(rows), 4) if rows else None

    linked = [r for r in elig if r['linked_pairs'] > 0]
    return {
        'ops': len(records),
        'tf_eligible': n,
        # main (denominator: TF-eligible ops)
        'hist_candidates': hist('greedy', elig),
        'hist_data_candidates': hist('data', elig),
        'hist_raw': hist('raw', elig),
        'share_0_candidates': share(lambda r: r['greedy'] == 0, elig),
        'share_ge2_candidates': share(lambda r: r['greedy'] >= 2, elig),
        'share_ge2_data_candidates': share(lambda r: r['data'] >= 2, elig),
        'coverage_k_all': {k: share(lambda r: r['greedy'] <= k, elig) for k in K_COVERAGE},
        'coverage_k_data': {k: share(lambda r: r['data'] <= k, elig) for k in K_COVERAGE},
        'max_candidates': max((r['greedy'] for r in elig), default=0),
        'candidate_classes': classes('candidate_classes', elig),
        'excluded_multi_use_classes': classes('multi_use_classes', elig),
        'excluded_linked_classes': classes('linked_classes', elig),
        'eligible_with_multi_use_exclusion': sum(bool(r['multi_use_classes']) for r in elig),
        'primary_is_multi_use': sum(r['primary_multi_use'] for r in elig),
        # linked pairs (fix 3): ops with >= 1 linked pair among their candidates, and their counts before/after
        'linked_ops': len(linked),
        'linked_ops_share': round(len(linked) / n, 4) if n else None,
        'linked_ops_hist_before': hist('pool', linked),
        'linked_ops_hist_after_greedy': hist('greedy', linked),
        'linked_ops_hist_after_drop_linked': hist('drop', linked),
        'hist_loop_tokens': hist('loop_tokens', elig),
        # secondary (denominator: all ops)
        'all_ops_hist_candidates': hist('greedy', records),
        'all_ops_share_ge2_candidates': share(lambda r: r['greedy'] >= 2, records),
    }


def markdown(report: dict) -> str:
    pct = lambda x: '-' if x is None else f'{100 * x:.1f}%'
    lines = ['Denominator: TF-eligible ops (TiledFusion.is_allowed at the op\'s initial state).', '',
             '| group | blocks | TF-eligible ops | 0 | 1 | 2 | 3 | 4 | 5+ | >=2 (all) | >=2 (data) | max | ops w/ linked pair |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for name, g in report['groups'].items():
        h = {int(k): v for k, v in g['hist_candidates'].items()}
        cols = [h.get(i, 0) for i in range(5)] + [sum(v for k, v in h.items() if k >= 5)]
        lines.append(f'| {name} | {report["blocks_per_group"].get(name, "")} | {g["tf_eligible"]} | '
                     + ' | '.join(map(str, cols))
                     + f' | {pct(g["share_ge2_candidates"])} | {pct(g["share_ge2_data_candidates"])} | {g["max_candidates"]}'
                     + f' | {g["linked_ops"]} ({pct(g["linked_ops_share"])}) |')
    for name in ('all', 'train'):
        if name not in report['groups']:
            continue
        g = report['groups'][name]
        lines += ['', f'### {name}',
                  f'- K coverage (share of TF-eligible ops with <= K candidates), all classes: {g["coverage_k_all"]}',
                  f'- K coverage, data (non-init) candidates: {g["coverage_k_data"]}',
                  f'- candidate classes: {g["candidate_classes"]}',
                  f'- excluded multi_use: {g["excluded_multi_use_classes"]} '
                  f'({g["eligible_with_multi_use_exclusion"]} ops; primary producers[-1] multi_use: {g["primary_is_multi_use"]})',
                  f'- excluded by the greedy linked rule: {g["excluded_linked_classes"]}',
                  f'- ops with a linked pair: {g["linked_ops"]}; candidates before {g["linked_ops_hist_before"]}, '
                  f'after greedy {g["linked_ops_hist_after_greedy"]}, after drop_linked {g["linked_ops_hist_after_drop_linked"]}',
                  f'- producer loop tokens per op: {g["hist_loop_tokens"]}',
                  f'- all ops (secondary): {g["ops"]} ops, candidates {g["all_ops_hist_candidates"]}, '
                  f'>=2: {pct(g["all_ops_share_ge2_candidates"])}']
    return '\n'.join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--blocks', default='data/fusion_blocks7/blocks')
    parser.add_argument('--pattern', default='*_block7_*.mlir')
    parser.add_argument('--split', default='data/fusion_blocks7/split.json', help='{"train": [models], "val": [models]}')
    parser.add_argument('--train-json', default='results/fusion_blocks7_results/baselines/mlir/base_train.json')
    parser.add_argument('--limit', type=int, default=0, help='first N files only (0 = all)')
    parser.add_argument('--no-prefuse', action='store_true', help='raw blocks (rows A/D) instead of prefused (B/C/E)')
    parser.add_argument('--out', required=True, help='JSON report; <out>.md and <out>_records.jsonl are written next to it')
    args = parser.parse_args()
    if os.path.exists(args.out):
        raise SystemExit(f'{args.out} exists; refusing to overwrite')

    from rl_autoschedular_v6 import env as env_module
    from rl_autoschedular_v6.actions import TiledFusion
    from rl_autoschedular_v6.fusion.config import FusionConfig
    from rl_autoschedular_v6.fusion.hooks import apply_fusion
    from rl_autoschedular_v6.fusion.learned_subset import SubsetParams, build_candidates
    from rl_autoschedular_v6.fusion.multi_tf import users_by_tag
    from rl_autoschedular_v6.state import extract_bench_features_from_file

    greedy_params = SubsetParams(max_candidates=NO_CAP, include_init_candidates=True, linked_rule='greedy_operand')
    drop_params = SubsetParams(max_candidates=NO_CAP, include_init_candidates=True, linked_rule='drop_linked')

    files = sorted(glob.glob(os.path.join(args.blocks, args.pattern)))
    files = files[:args.limit] if args.limit else files
    split = json.load(open(args.split)) if os.path.exists(args.split) else {}
    val_models = set(split.get('val', []))
    train_benchs = set(json.load(open(args.train_json))) if os.path.exists(args.train_json) else set()
    if not split or not train_benchs:
        print(f'warning: split ({args.split}) or train json ({args.train_json}) missing: groups train/val incomplete')

    def group_of(bench_name: str) -> str:
        if model_of(bench_name) in val_models:
            return 'val'
        return 'train' if bench_name in train_benchs else 'no_baseline'

    start = time.time()
    benchs, load_errors = [], {}
    for f in files:
        name = os.path.basename(f)[:-len('.mlir')]
        try:
            benchs.append(extract_bench_features_from_file(name, f, 1))
        except Exception as e:  # noqa: BLE001
            load_errors[name] = str(e)[:300]
    if not args.no_prefuse:
        benchs = apply_fusion(benchs, FusionConfig(prefuse=True))

    records = []
    for idx, bench in enumerate(benchs):
        users = users_by_tag(bench)
        env = env_module.Env()
        state = env.reset(benchs, idx)
        while state is not None:
            rec = consumer_record(state, bench, users, greedy_params, drop_params, build_candidates)
            rec['tf_eligible'] = TiledFusion.is_allowed(state)
            records.append(rec)
            state = env.get_next_op_state(state)
        if (idx + 1) % 200 == 0:
            print(f'[{idx + 1}/{len(benchs)}] {time.time() - start:.0f}s', flush=True)

    by_group: dict[str, list] = {'all': records}
    blocks_per_group = Counter({'all': len(benchs)})
    for bench in benchs:
        blocks_per_group[group_of(bench.bench_name)] += 1
        blocks_per_group[f'model:{model_of(bench.bench_name)}'] += 1
    for r in records:
        by_group.setdefault(group_of(r['bench']), []).append(r)
        by_group.setdefault(f'model:{model_of(r["bench"])}', []).append(r)
    order = ['all', 'train', 'val', 'no_baseline'] + sorted(k for k in by_group if k.startswith('model:'))

    report = {
        'blocks': len(benchs), 'files': len(files), 'prefused': not args.no_prefuse,
        'config': os.environ.get('CONFIG_FILE_PATH', ''), 'seconds': round(time.time() - start),
        'load_errors': load_errors, 'blocks_per_group': dict(blocks_per_group),
        'groups': {k: summarize(by_group[k]) for k in order if k in by_group},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(report, f, indent=1)
    stem = args.out.rsplit('.', 1)[0]
    with open(stem + '_records.jsonl', 'w') as f:
        for r in records:
            f.write(json.dumps(r) + '\n')
    md = markdown(report)
    with open(stem + '.md', 'w') as f:
        f.write(md + '\n')
    print(md)


if __name__ == '__main__':
    main()
