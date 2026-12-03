"""Learned producer-subset Tiled Fusion (`fusion.learned_subset_tf`): settings, candidate list, logging.

Design: `fusion/LEARNED_SUBSET_DESIGN.md`. With the switch `off` (default) nothing here is called and v6 is
unchanged. With `learned` the agent chooses WHICH candidate producers TF fuses (one Bernoulli bit per
candidate slot, pointer-style head, `fusion/subset_model.py`); with `random` every valid bit is fused with
p = 0.5 and the bits are not learned (control row).

This module has no torch / MLIR dependency at import time (the candidate builder takes `users` from
`multi_tf.users_by_tag`).

Candidate list of a consumer (`build_candidates`), in this order:
1. distinct Linalg producers of the consumer, operand = the smallest operand index that reads it,
   sorted by operand index (stable, not parse order);
2. `multi_use` excluded: the producer's result has a user other than this consumer (hard constraint:
   TF of such a producer gives wrong outputs, smoke check 2026-11-30);
3. init producers excluded unless `include_init_candidates` (PROVISIONAL, decision 2);
4. linked pairs (one is a producer of the other) resolved by `linked_rule` (PROVISIONAL, decision 9):
   `greedy_operand` keeps the earlier one in operand order, `drop_linked` drops both;
5. at most `max_candidates` (K, PROVISIONAL, decision 1) kept, the first K in operand order.
"""

from collections import Counter
from dataclasses import dataclass, field, fields
from functools import cache
from typing import TYPE_CHECKING, Any, Callable, Optional

if TYPE_CHECKING:
    from rl_autoschedular_v6.state import BenchmarkFeatures, OperationFeatures

MODES = ('off', 'learned', 'random')
LINKED_RULES = ('greedy_operand', 'drop_linked')
EMPTY_SUBSET = ('tp', 'forbid')
ON_TRANSFORM_FAILURE = ('penalty',)     # other options (dry-run mask, fallback) are not implemented: decision 4
MAX_K = 16
# Edge classes as `multi_tf.short_class` prints them; the index is the one-hot / embedding id.
EDGE_CLASSES = ('green', 'init', 'red', 'epilogue', 'partial', 'halo', 'shuffle', 'unparsed', 'unknown')
EXCLUSION_REASONS = ('multi_use', 'init', 'linked', 'over_k')


@dataclass(frozen=True)
class SubsetParams:
    """`fusion.learned_subset_params`. Every default is PROVISIONAL (decision number in brackets)."""
    max_candidates: int = 4                  # K slots (decision 1; set from candidate_stats)
    include_init_candidates: bool = True     # offer init/fill producers (decision 2)
    linked_rule: str = 'greedy_operand'      # linked pairs in learned mode (decision 9)
    empty_subset: str = 'tp'                 # 'tp': no bit set = TP of the consumer; 'forbid': >= 1 bit (decision 3)
    on_transform_failure: str = 'penalty'    # -5 as any failed transform, no fallback (decision 4)

    def __post_init__(self):
        if not isinstance(self.max_candidates, int) or isinstance(self.max_candidates, bool) \
                or not 1 <= self.max_candidates <= MAX_K:
            raise ValueError(f'learned_subset_params.max_candidates must be an int in [1, {MAX_K}], got {self.max_candidates!r}')
        if not isinstance(self.include_init_candidates, bool):
            raise ValueError(f'learned_subset_params.include_init_candidates must be a bool, got {self.include_init_candidates!r}')
        for name, allowed in (('linked_rule', LINKED_RULES), ('empty_subset', EMPTY_SUBSET),
                              ('on_transform_failure', ON_TRANSFORM_FAILURE)):
            if getattr(self, name) not in allowed:
                raise ValueError(f'learned_subset_params.{name} must be one of {allowed}, got {getattr(self, name)!r}')

    @classmethod
    def from_dict(cls, section: dict[str, Any]) -> 'SubsetParams':
        known = {f.name for f in fields(cls)}
        unknown = set(section) - known
        if unknown:
            raise ValueError(f'unknown learned_subset_params keys: {sorted(unknown)} (known: {sorted(known)})')
        return cls(**section)


@dataclass(frozen=True)
class SubsetSettings:
    mode: str                 # 'learned' | 'random'
    params: SubsetParams

    @property
    def k(self) -> int:
        return self.params.max_candidates

    @property
    def learned(self) -> bool:
        return self.mode == 'learned'


def validate(fusion) -> None:
    """Called by FusionConfig.__post_init__: switch value, params, and the other switches (decision 5)."""
    if fusion.learned_subset_tf not in MODES:
        raise ValueError(f'fusion.learned_subset_tf must be one of {MODES}, got {fusion.learned_subset_tf!r}')
    if not isinstance(fusion.learned_subset_params, dict):
        raise ValueError('fusion.learned_subset_params must be an object')
    SubsetParams.from_dict(fusion.learned_subset_params)
    if fusion.learned_subset_tf == 'off':
        return
    # PROVISIONAL (decision 5): the switches that choose TF's producer(s) by rule, and the tile guard
    # (which reads one producer), are rejected when the agent chooses the subset.
    clashes = [flag for flag in ('multi_producer_tf', 'producer_select', 'tile_guard') if getattr(fusion, flag)]
    if clashes:
        raise ValueError(f'fusion.learned_subset_tf={fusion.learned_subset_tf!r} cannot be combined with {clashes}')


def load_fusion_config():
    """Indirection: every learned-subset hook reads the config through this one name (tests patch it)."""
    from rl_autoschedular_v6.fusion.config import load_fusion_config as load
    return load()


@cache
def _settings(mode: str, items: tuple) -> SubsetSettings:
    return SubsetSettings(mode, SubsetParams.from_dict(dict(items)))


def active() -> Optional[SubsetSettings]:
    """The settings when the switch is on, else None (the only test every hook makes)."""
    cfg = load_fusion_config()
    mode = getattr(cfg, 'learned_subset_tf', 'off')
    if mode == 'off':
        return None
    return _settings(mode, tuple(sorted(cfg.learned_subset_params.items())))


# --------------------------------------------------------------------------------------------- candidates

@dataclass(frozen=True)
class Candidate:
    tag: str
    operand: int              # smallest operand index of the consumer that reads it (inputs then inits)
    edge_class: str           # one of EDGE_CLASSES
    position: int             # index in bench.operation_tags when the op state was built (fusion order)
    features: Any = field(compare=False, repr=False)   # OperationFeatures copy (observation slot)


@dataclass(frozen=True)
class CandidateSet:
    candidates: tuple[Candidate, ...]
    excluded: dict[str, tuple[str, ...]]   # reason -> edge classes of the producers left out
    raw: int                               # distinct Linalg producers
    pool: int                              # after multi_use / init, before the linked rule
    linked_pairs: int                      # linked pairs inside the pool

    def tags(self) -> list[str]:
        return [c.tag for c in self.candidates]


def class_index(edge_class: str) -> int:
    return EDGE_CLASSES.index(edge_class) if edge_class in EDGE_CLASSES else EDGE_CLASSES.index('unknown')


def linked(a: str, b: str, bench: 'BenchmarkFeatures') -> bool:
    """One of a, b is a producer of the other (same rule as multi_tf._linked)."""
    def feeds(p, c):
        return c in bench.operations and any(t == p for t, _ in bench.operations[c].producers)
    return feeds(a, b) or feeds(b, a)


def build_candidates(consumer: 'OperationFeatures', consumer_tag: str, bench: 'BenchmarkFeatures',
                     params: SubsetParams, users: dict[str, set],
                     edge_class_fn: Optional[Callable] = None) -> CandidateSet:
    """Candidate producers of `consumer` (see the module docstring for the rules and their order)."""
    if edge_class_fn is None:
        from rl_autoschedular_v6.fusion.producer_select import edge_class as edge_class_fn
    from rl_autoschedular_v6.fusion.multi_tf import short_class

    first: dict[str, int] = {}
    for tag, operand in consumer.producers:
        if tag in bench.operations:
            first[tag] = min(first.get(tag, operand), operand)

    def cls_of(tag, operand):
        try:
            c = short_class(edge_class_fn(consumer, bench.operations[tag], operand))
        except Exception:  # noqa: BLE001  (unparsable maps: still a candidate, class 'unknown')
            return 'unknown'
        return c if c in EDGE_CLASSES else 'unknown'

    excluded: dict[str, list[str]] = {r: [] for r in EXCLUSION_REASONS}
    pool: list[Candidate] = []
    for tag, operand in sorted(first.items(), key=lambda p: p[1]):
        cls = cls_of(tag, operand)
        if users.get(tag, set()) - {consumer_tag}:
            excluded['multi_use'].append(cls)
        elif cls == 'init' and not params.include_init_candidates:
            excluded['init'].append(cls)
        else:
            pool.append(Candidate(tag, operand, cls, bench.operation_tags.index(tag), bench.operations[tag].copy()))

    linked_pairs = sum(linked(a.tag, b.tag, bench) for i, a in enumerate(pool) for b in pool[i + 1:])
    kept: list[Candidate] = []
    for c in pool:
        if params.linked_rule == 'greedy_operand':
            drop = any(linked(c.tag, k.tag, bench) for k in kept)
        else:  # drop_linked
            drop = any(linked(c.tag, o.tag, bench) for o in pool if o is not c)
        if drop:
            excluded['linked'].append(c.edge_class)
        else:
            kept.append(c)
    excluded['over_k'] = [c.edge_class for c in kept[params.max_candidates:]]
    return CandidateSet(tuple(kept[:params.max_candidates]), {r: tuple(v) for r, v in excluded.items()},
                        raw=len(first), pool=len(pool), linked_pairs=linked_pairs)


def chosen(cset: CandidateSet, bits: list[int]) -> list[Candidate]:
    """Candidates whose bit is set (bits beyond the candidate list are ignored: those slots are masked)."""
    return [c for c, b in zip(cset.candidates, bits) if b]


def fusion_order(cands: list[Candidate]) -> list[tuple[str, int]]:
    """[(tag, operand)] nearest the consumer first (decreasing position), as multi_tf.fusion_order."""
    return [(c.tag, c.operand) for c in sorted(cands, key=lambda c: c.position, reverse=True)]


def choice_stats(cset: CandidateSet, bits: list[int]) -> dict:
    """Edge classes of the fused / offered-but-skipped candidates and of the exclusions (action.tf_stats)."""
    fused = Counter(c.edge_class for c, b in zip(cset.candidates, bits) if b)
    skipped = Counter(c.edge_class for c, b in zip(cset.candidates, bits) if not b)
    stats = {'subset_fused': dict(fused), 'subset_skipped': dict(skipped)}
    for reason, classes in cset.excluded.items():
        stats[f'subset_excluded_{reason}'] = dict(Counter(classes))
    return stats


# ------------------------------------------------------------------------------------------------ logging

def _outcomes(history: list[list], rewards: list[float], timed_out: bool):
    """(action, outcome) for learned-subset TF actions and for TPs made from an empty subset,
    aligned with the rewards as Env.__apply_sequence produces them (same walk as multi_tf.tf_outcomes)."""
    from rl_autoschedular_v6.actions import TiledFusion
    from rl_autoschedular_v6.fusion.multi_tf import FAILURE_REWARD

    pos = 0
    for op_seq in reversed(history):
        failed_before = False
        for action in op_seq:
            n = len(action.sub_actions) + 1
            own = rewards[pos:pos + n]
            pos += n
            failed = bool(own) and own[0] == FAILURE_REWARD
            is_subset_tf = isinstance(action, TiledFusion) and getattr(action, 'subset_bits', None) is not None
            if is_subset_tf or getattr(action, 'from_empty_subset', False):
                if timed_out:
                    outcome = 'timeout'
                elif failed_before:
                    outcome = 'not_applied'
                else:
                    outcome = 'failed' if failed else 'ok'
                yield action, outcome
            failed_before = failed_before or failed


def iteration_summary(histories: list[list[list]], rewards: list[list[float]], timed_out: list[bool]) -> dict:
    """Extra keys of the per-iteration TF log line (logs/train/tf_actions) when the switch is on."""
    outcomes, empty = Counter(), Counter()
    kinds = ('subset_fused', 'subset_skipped') + tuple(f'subset_excluded_{r}' for r in EXCLUSION_REASONS)
    classes = {k: Counter() for k in kinds}
    with_class, failed_with_class, size = Counter(), Counter(), Counter()
    for history, rs, t in zip(histories, rewards, timed_out):
        for action, outcome in _outcomes(history, list(rs), t):
            if getattr(action, 'from_empty_subset', False):
                empty[outcome] += 1
                continue
            outcomes[outcome] += 1
            stats = action.tf_stats
            for k in kinds:
                classes[k].update(stats.get(k, {}))
            fused = stats.get('subset_fused', {})
            size[sum(fused.values())] += 1
            if outcome in ('ok', 'failed'):
                for cls in fused:
                    with_class[cls] += 1
                    failed_with_class[cls] += outcome == 'failed'
    return {
        'subset_tf_actions': sum(outcomes.values()),
        'subset_outcomes': dict(outcomes),
        'subset_empty_as_tp': dict(empty),
        'subset_size_per_tf': {str(k): v for k, v in sorted(size.items())},
        **{f'{k}_by_class': dict(v) for k, v in classes.items()},
        # TF actions (applied or failed) that fused >= 1 producer of the class, and the share that failed
        'subset_tf_with_class': dict(with_class),
        'subset_failure_rate_by_class': {c: round(failed_with_class[c] / n, 4) for c, n in with_class.items()},
    }
