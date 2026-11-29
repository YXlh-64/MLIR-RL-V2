"""Smoke check of multi-producer TF (fusion.multi_producer_tf) on real blocks; nothing is timed.

For each block (prefused, as rows B and C train on), each op where TF is allowed and two
tile settings (every parallel loop tiled to min(T, ub/2) for T = 8 and 32, when that is a
power of two dividing ub):
  off: the v5 TF (primary producer) applied to the block -> ok / failed
  on : Env.step with the flag on (dry run, fallback) then the chosen TF applied
       -> all_fused / fallback_primary / primary_only, or failed:<mode>
Optionally (--check N) the first N all_fused results are compared with the original
program on random inputs (fusion/check.py, JIT).

Usage (repo root, MLIR env, AstDumper):
    CONFIG_FILE_PATH=config/fusion/blocks7_C.json python scripts/fusion_data/smoke_multi_tf.py \
        --blocks data/fusion_blocks7/blocks --pattern 'resnet18_block7_*.mlir' --limit 100 --check 20 --out <json>
"""

import argparse
import glob
import json
import os
import time
from collections import Counter


def tile_params(state, target: int) -> list[int]:
    """TF parameters (index p: tile = 2**(p-1)) tiling each parallel loop to min(target, ub/2)."""
    params = []
    for loop in state.operation_features.nested_loops:
        ts = min(target, loop.upper_bound // 2)
        ok = loop.iterator_type.value == 'parallel' and ts >= 1 and (ts & (ts - 1)) == 0 and loop.upper_bound % ts == 0
        params.append(ts.bit_length() if ok else 0)          # 2**(p-1) == ts  <=>  p == ts.bit_length()
    return params


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--blocks', default='data/fusion_blocks7/blocks')
    parser.add_argument('--pattern', default='resnet18_block7_*.mlir')
    parser.add_argument('--limit', type=int, default=100)
    parser.add_argument('--tiles', type=int, nargs='+', default=[8, 32])
    parser.add_argument('--check', type=int, default=0, help='allclose-check the first N all_fused results')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    from mlir.ir import Context, Module
    from rl_autoschedular_v6 import env as env_module
    from rl_autoschedular_v6.actions import TiledFusion
    from rl_autoschedular_v6.fusion import multi_tf
    from rl_autoschedular_v6.fusion.check import check_equivalent
    from rl_autoschedular_v6.fusion.config import FusionConfig
    from rl_autoschedular_v6.fusion.hooks import apply_fusion
    from rl_autoschedular_v6.state import extract_bench_features_from_file

    files = sorted(glob.glob(os.path.join(args.blocks, args.pattern)))[:args.limit]
    benchs = [extract_bench_features_from_file(os.path.basename(f)[:-5], f, 1) for f in files]
    benchs = apply_fusion(benchs, FusionConfig(prefuse=True))

    def applies(code: str, action) -> tuple[bool, str]:
        try:
            with Context():
                module = Module.parse(code)
                action.apply(module)
                return True, str(module)
        except Exception as e:  # noqa: BLE001
            return False, str(e)[:300]

    off, on = Counter(), Counter()
    classes = {'fused': Counter(), 'left_out': Counter(), 'left_out_multi_use': Counter(), 'dropped': Counter()}
    checks, examples, cases = [], {}, 0
    start = time.time()
    for idx, bench in enumerate(benchs):
        env = env_module.Env()
        state = env.reset(benchs, idx)
        while state is not None:
            if TiledFusion.is_allowed(state):
                for target in args.tiles:
                    params = tile_params(state, target)
                    if not any(params):
                        continue
                    cases += 1
                    # off: v5
                    env_module.load_fusion_config = lambda: FusionConfig(prefuse=True)
                    ok, _ = applies(bench.code, TiledFusion(params, state))
                    off['ok' if ok else 'failed'] += 1
                    # on: decision at step time, then the chosen TF applied
                    env_module.load_fusion_config = lambda: FusionConfig(prefuse=True, multi_producer_tf=True)
                    probe = env_module.Env()
                    probe_state = probe.reset(benchs, idx)
                    while probe_state.operation_tag != state.operation_tag:
                        probe_state = probe.get_next_op_state(probe_state)
                    action = TiledFusion(params, probe_state)
                    probe.step(probe_state, action)
                    ok, result = applies(bench.code, action)
                    outcome = action.tf_mode if ok else f'failed:{action.tf_mode}'
                    on[outcome] += 1
                    for kind in classes:
                        classes[kind].update(action.tf_stats.get(kind, {}))
                    examples.setdefault(outcome, f'{bench.bench_name} {state.operation_tag} {action}'
                                        + ('' if ok else f' :: {result}'))
                    if ok and outcome == 'all_fused' and len(checks) < args.check:
                        same, err = check_equivalent(bench.code, result)
                        checks.append({'bench': bench.bench_name, 'op': state.operation_tag, 'action': str(action),
                                       'allclose': same, 'max_abs_err': err})
            state = env.get_next_op_state(state)
        print(f'[{idx + 1}/{len(benchs)}] {bench.bench_name}: cases {cases}, off {dict(off)}, on {dict(on)}', flush=True)

    report = {
        'blocks': len(benchs), 'tf_cases': cases, 'tile_targets': args.tiles, 'seconds': round(time.time() - start),
        'flag_off': dict(off), 'flag_on': dict(on),
        'extras_fused_by_class': dict(classes['fused']), 'extras_left_out_by_class': dict(classes['left_out']),
        'extras_left_out_multi_use_by_class': dict(classes['left_out_multi_use']),
        'extras_dropped_by_class': dict(classes['dropped']),
        'dry_run_cache_entries': len(multi_tf._DRY_RUN_CACHE),
        'allclose_checks': checks, 'examples': examples,
    }
    with open(args.out, 'w') as f:
        json.dump(report, f, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k not in ('allclose_checks', 'examples')}, indent=1))
    print('allclose:', Counter(c['allclose'] for c in checks))


if __name__ == '__main__':
    main()
