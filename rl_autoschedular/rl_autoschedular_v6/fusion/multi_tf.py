"""Multi-producer Tiled Fusion (`fusion.multi_producer_tf`, row blocks7_C).

v5 TF fuses one producer (`producers[-1]`, or M4's choice: the *primary*). With the
flag on, TF tiles the consumer and fuses every producer of the consumer into the
same scf.forall (chained `fuse_into_containing_op`, `transforms.transform_TF_multi`).

Which producers (`select`):
- the primary, then the other distinct producers in operand order;
- a producer linked to one already selected (one is a producer of the other) is
  LEFT OUT: fusing it would also rewrite the use inside the other's fused clone,
  which the feature lists cannot express. Counted by edge class (`left_out`).
- an extra producer whose result has any user other than this consumer (another op,
  or the function return) is LEFT OUT too (`left_out_multi_use`): the smoke check
  (2026-11-30) found TF of such a producer into a strided conv leaves the value
  used outside the forall wrong (resnet18_block7_31/32; also with the v5 single-
  producer TF, which is kept unchanged for the primary).
Fusion order: nearest the consumer first (reverse body order).

When (`resolve`, called by `Env.step` before the features are updated):
the all-producer TF is dry-run on the benchmark code with this op's earlier
actions applied (cached). If it fails, the action falls back to the primary only,
i.e. exactly the v5 TF. Deciding at step time keeps the feature lists (fused clones
the agent schedules next) consistent with what is applied. A TF that then fails
when the sequence is applied is a failure (-5), as in v5.

Logging (`iteration_summary`, written by ppo.collect_trajectory to
logs/train/tf_actions, one JSON line per iteration, for every row):
outcome per TF action = all_fused | fallback_primary | primary_only, or
failed:<mode> (the transform failed when applied, reward -5), not_applied (an
earlier action of the same op failed), timeout (the benchmark timed out); plus
the edge classes (init / epilogue / partial / halo / shuffle / red / green /
unparsed) of the extras fused, left out (linked), left out (multi-use) and dropped (fallback).
"""

from collections import Counter
from typing import TYPE_CHECKING

from rl_autoschedular_v6.fusion.producer_select import edge_class

if TYPE_CHECKING:
    from rl_autoschedular_v6.actions import TiledFusion
    from rl_autoschedular_v6.state import BenchmarkFeatures, OperationState

FAILURE_REWARD = -5.0          # Env.__action_reward(False)
_DRY_RUN_CACHE: dict[tuple, bool] = {}
_CACHE_LIMIT = 200_000


def short_class(cls: str) -> str:
    return cls.split(':')[-1]


def _class_counts(state: 'OperationState', bench: 'BenchmarkFeatures', producers: list[tuple[str, int]]) -> dict:
    counts = Counter()
    for tag, operand in producers:
        try:
            counts[short_class(edge_class(state.operation_features, bench.operations[tag], operand))] += 1
        except Exception:  # noqa: BLE001  (statistics only)
            counts['unknown'] += 1
    return dict(counts)


def _linked(a: str, b: str, bench: 'BenchmarkFeatures') -> bool:
    def feeds(p, c):
        return c in bench.operations and any(t == p for t, _ in bench.operations[c].producers)
    return feeds(a, b) or feeds(b, a)


_USERS_CACHE: dict[tuple, dict[str, set]] = {}


def users_by_tag(bench: 'BenchmarkFeatures') -> dict[str, set]:
    """{tag: tags (or op names, e.g. func.return) of the ops using its results}, from the benchmark code (cached)."""
    from mlir.ir import Context, Module
    from rl_autoschedular_v6.fusion.views import walk_ops

    key = (bench.bench_name, len(bench.code), hash(bench.code))
    if key not in _USERS_CACHE:
        def tag_of(op):
            return str(op.attributes['tag']).strip('"') if 'tag' in op.attributes else op.name
        found = {}
        with Context():
            module = Module.parse(bench.code)
            for op in walk_ops(module, lambda o: 'tag' in o.attributes):
                found[tag_of(op)] = {tag_of(use.owner) for r in op.results for use in r.uses}
        if len(_USERS_CACHE) >= 10_000:
            _USERS_CACHE.clear()
        _USERS_CACHE[key] = found
    return _USERS_CACHE[key]


def select(state: 'OperationState', bench: 'BenchmarkFeatures',
           users: dict[str, set] | None = None) -> tuple[list[tuple[str, int]], list[tuple[str, int]], list[tuple[str, int]]]:
    """(selected [(tag, operand)] with the primary first, left out (linked), left out (multi-use)).
    `users`: users_by_tag(bench); None = no multi-use check."""
    first: dict[str, int] = {}
    for tag, operand in state.operation_features.producers:
        first[tag] = min(first.get(tag, operand), operand)
    selected = [(state.producer_tag, state.producer_operand_idx)]
    linked, multi_use = [], []
    for tag, operand in sorted(first.items(), key=lambda p: p[1]):
        if tag == state.producer_tag or tag not in bench.operations:
            continue
        if users is not None and users.get(tag, set()) - {state.operation_tag}:
            multi_use.append((tag, operand))
        elif any(_linked(tag, other, bench) for other, _ in selected):
            linked.append((tag, operand))
        else:
            selected.append((tag, operand))
    return selected, linked, multi_use


def fusion_order(selected: list[tuple[str, int]], bench: 'BenchmarkFeatures') -> list[tuple[str, int]]:
    """Nearest the consumer first: decreasing position in the benchmark's op order."""
    return sorted(selected, key=lambda p: bench.operation_tags.index(p[0]), reverse=True)


def dry_run(action: 'TiledFusion', state: 'OperationState', bench: 'BenchmarkFeatures',
            order: list[tuple[str, int]]) -> bool:
    """Does the all-producer TF apply to the benchmark code after this op's earlier actions? (cached)"""
    from mlir.ir import Context, Module
    from rl_autoschedular_v6.transforms import transform_TF_multi

    key = (bench.bench_name, state.operation_tag, tuple(str(a) for a in state.current_history),
           tuple(action.parallel_params), tuple(tag for tag, _ in order))
    if key not in _DRY_RUN_CACHE:
        try:
            with Context():
                module = Module.parse(bench.code)
            for earlier in state.current_history:
                earlier.apply(module)
            transform_TF_multi(module, state.operation_tag,
                               [(tag, action.fused_tag(tag)) for tag, _ in order], action.parallel_params)
            ok = True
        except Exception:  # noqa: BLE001  (any failure means: fall back to the primary)
            ok = False
        if len(_DRY_RUN_CACHE) >= _CACHE_LIMIT:
            _DRY_RUN_CACHE.clear()
        _DRY_RUN_CACHE[key] = ok
    return _DRY_RUN_CACHE[key]


def resolve(action: 'TiledFusion', state: 'OperationState', bench: 'BenchmarkFeatures') -> None:
    """Choose the producers `action` fuses (sets action.multi_producers, tf_mode, tf_stats)."""
    if action.resolved:
        return
    selected, linked, multi_use = select(state, bench, users_by_tag(bench))
    extras = selected[1:]
    stats = {'left_out': _class_counts(state, bench, linked),
             'left_out_multi_use': _class_counts(state, bench, multi_use)}
    if not extras:
        action.set_multi_producers(None, 'primary_only', stats)
        return
    order = fusion_order(selected, bench)
    if dry_run(action, state, bench, order):
        action.set_multi_producers(order, 'all_fused', {**stats, 'fused': _class_counts(state, bench, extras)})
    else:
        action.set_multi_producers(None, 'fallback_primary', {**stats, 'dropped': _class_counts(state, bench, extras)})


def tf_outcomes(history: list[list], rewards: list[float], timed_out: bool) -> list[tuple['TiledFusion', str]]:
    """(TF action, outcome) for one benchmark, aligning rewards as Env.__apply_sequence produces them."""
    from rl_autoschedular_v6.actions import TiledFusion

    found, pos = [], 0
    for op_seq in reversed(history):
        failed_before = False
        for action in op_seq:
            n = len(action.sub_actions) + 1
            own = rewards[pos:pos + n]
            pos += n
            failed = bool(own) and own[0] == FAILURE_REWARD
            if isinstance(action, TiledFusion):
                if timed_out:
                    outcome = 'timeout'
                elif failed_before:
                    outcome = 'not_applied'
                elif failed:
                    outcome = f'failed:{action.tf_mode}'
                else:
                    outcome = action.tf_mode
                found.append((action, outcome))
            failed_before = failed_before or failed
    return found


def iteration_summary(histories: list[list[list]], rewards: list[list[float]], timed_out: list[bool]) -> dict:
    """Counts over one iteration's benchmarks (JSON-ready)."""
    outcomes = Counter()
    classes = {'fused': Counter(), 'left_out': Counter(), 'left_out_multi_use': Counter(), 'dropped': Counter()}
    fused_per_tf, left_out_per_tf = Counter(), Counter()
    for history, rs, t in zip(histories, rewards, timed_out):
        for action, outcome in tf_outcomes(history, list(rs), t):
            outcomes[outcome] += 1
            for kind in classes:
                classes[kind].update(action.tf_stats.get(kind, {}))
            fused_per_tf[sum(action.tf_stats.get('fused', {}).values())] += 1
            left_out_per_tf[sum(action.tf_stats.get('left_out', {}).values())
                            + sum(action.tf_stats.get('left_out_multi_use', {}).values())] += 1
    return {
        'tf_actions': sum(outcomes.values()),
        'outcomes': dict(outcomes),
        'extras_fused_by_class': dict(classes['fused']),
        'extras_left_out_by_class': dict(classes['left_out']),
        'extras_left_out_multi_use_by_class': dict(classes['left_out_multi_use']),
        'extras_dropped_by_class': dict(classes['dropped']),
        'extras_fused_per_tf': {str(k): v for k, v in sorted(fused_per_tf.items())},
        'extras_left_out_per_tf': {str(k): v for k, v in sorted(left_out_per_tf.items())},
    }

