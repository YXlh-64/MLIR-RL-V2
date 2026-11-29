"""Tiled-fusion outcomes per training row, from <run>/logs/train/tf_actions (one JSON line per iteration,
written by ppo.collect_trajectory; see rl_autoschedular_v6/fusion/multi_tf.py). Stdlib only.

    python scripts/fusion_data/tf_stats.py [--last N] RUN_DIR [RUN_DIR ...]
    python scripts/fusion_data/tf_stats.py /scratch/mh8826/fusion_runs/blocks7_{A,B,C}
"""

import argparse
import json
import os
from collections import Counter

OUTCOMES = ['all_fused', 'fallback_primary', 'primary_only', 'failed:all_fused', 'failed:fallback_primary',
            'failed:primary_only', 'not_applied', 'timeout']


def load(run: str, last: int) -> tuple[int, Counter, dict[str, Counter]]:
    path = os.path.join(run, 'logs', 'train', 'tf_actions')
    if not os.path.exists(path):
        return 0, Counter(), {}
    lines = [json.loads(x) for x in open(path) if x.strip()]
    lines = lines[-last:] if last else lines
    outcomes, classes = Counter(), {k: Counter() for k in ('fused', 'left_out', 'dropped')}
    for d in lines:
        outcomes.update(d['outcomes'])
        for k in classes:
            classes[k].update(d.get(f'extras_{k}_by_class', {}))
    return len(lines), outcomes, classes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('runs', nargs='+')
    parser.add_argument('--last', type=int, default=0, help='only the last N iterations (0 = all)')
    args = parser.parse_args()
    print('| run | iterations | TF actions | ' + ' | '.join(OUTCOMES) + ' | extras fused | left out (linked) | left out (multi-use) | dropped (fallback) |')
    print('|---' * (len(OUTCOMES) + 7) + '|')
    for run in args.runs:
        n, outcomes, classes = load(run, args.last)
        total = sum(outcomes.values())
        share = [f'{outcomes[o]} ({100 * outcomes[o] / total:.0f}%)' if total else '0' for o in OUTCOMES]
        fmt = lambda c: ', '.join(f'{k} {v}' for k, v in c.most_common()) or '-'
        print(f'| {os.path.basename(run.rstrip("/"))} | {n} | {total} | ' + ' | '.join(share)
              + f' | {fmt(classes.get("fused", Counter()))} | {fmt(classes.get("left_out", Counter()))}'
              f' | {fmt(classes.get("left_out_multi_use", Counter()))} | {fmt(classes.get("dropped", Counter()))} |')


if __name__ == '__main__':
    main()
