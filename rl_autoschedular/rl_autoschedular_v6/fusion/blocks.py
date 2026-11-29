"""Producer-keeping fixed-size blocks from full models (the "blocks7" training data).

Same split idea as the old blocks (`data_utils/extract/extract_blocks.py`): each
block is grown backward from a seed consumer. Unlike them, a block keeps every
producer that fits (the old ones kept one consumer->producer path, so 0
multi-producer ops survived), and blocks come from the new models
(data/fusion_units/models.json), never from data/ops_and_blocks or eval models.

1. Parse as `units.analyze` does. Candidates = `units._sequence` (no free ops,
   weights, timing ops) minus weight-only ops (see 4). Seeds = candidates holding >= 1 AstDumper-tagged Linalg op.
2. Producers of a candidate = candidates defining its operands, in operand order
   (own ins, then outs, then values read inside its regions), deduplicated.
3. Block size = Linalg ops the AstDumper numbers in the extracted file, which
   includes the free ops `extract_unit` clones in (zero-init fills...). It is
   counted over the UNION of the positions' free closures, so a fill shared by
   several matmuls counts once (it is cloned once).
4. Growth from {seed}: breadth-first over the producers of the ops in the block;
   a producer is added if the total stays <= size, else skipped (next one tried);
   stop at total == size. Non-Linalg candidates (reshapes, slices, ...) cost 0, so
   edges are followed through them. Total < size when the queue is empty: the
   seed is skipped (`not_enough_producers`).
   Weight-only ops (every input transitively from weights: tensor constants, free
   ops, and function arguments that are not real model inputs, e.g. BatchNorm
   eps->sqrt->reciprocal chains on lifted buffers) are not candidates: their
   results become block arguments and never take a block slot.
5. Plans grouped by `units._signature`; weight = occurrences. One file per
   signature (`extract_unit` on the first occurrence, up to 2 more tried on an
   extraction error). A block whose extracted file does not have exactly `size`
   ops is rejected (`failed`), never written.

Leakage guard: a model in `eval_set` raises `units.EvalModelLeakage`.
"""

from collections import deque
from dataclasses import dataclass, fields
from typing import Any, Callable
import os

from rl_autoschedular_v6.fusion.classify import classify_text
from rl_autoschedular_v6.fusion.eval_set import excluded_names
from rl_autoschedular_v6.fusion.unit_extract import (
    UnitSkip, _free_closure, extract_unit, free_positions, is_tensor, op_pos, public_function, stamp_positions,
    value_pos,
)
from rl_autoschedular_v6.fusion.units import EvalModelLeakage, _sequence, _signature, _unit_stats, model_name
from rl_autoschedular_v6.fusion.views import BackendError, parse_module, tag_module, walk_ops

EXTRACT_TRIES = 3   # first occurrence + up to 2 more, on an extraction error only


@dataclass(frozen=True)
class BlockParams:
    size: int = 7
    skip_pure_elementwise: bool = False   # require >= 1 op with a reduction iterator
    eval_set: str = ''                    # eval-set JSON (fusion/eval_set.py); '' = no guard

    @classmethod
    def from_dict(cls, section: dict[str, Any]) -> 'BlockParams':
        known = {f.name for f in fields(cls)}
        unknown = set(section) - known
        if unknown:
            raise ValueError(f'unknown block params: {sorted(unknown)} (known: {sorted(known)})')
        return cls(**section)


@dataclass
class Plan:
    seed: int
    positions: list[int]   # sorted body positions
    signature: str = ''


@dataclass
class BlockAnalysis:
    plans: list[Plan]
    skipped_seeds: dict[str, int]
    model_op_names: set[str]
    weight_only: list[int]   # body positions of weight-only ops (block inputs, never in a block)


# ---------------------------------------------------------------- growth (pure)

def grow(seed: int, size: int, producers: dict[int, list[int]],
         total_of: Callable[[set[int]], int]) -> tuple[set[int] | None, str]:
    """Grow a block backward from `seed`; (positions, '') or (None, skip reason).

    `total_of(block)` = Linalg ops the extracted block would have."""
    block = {seed}
    total = total_of(block)
    if total > size:
        return None, 'seed_too_large'
    queue = deque(producers.get(seed, []))
    queued = set(queue) | {seed}
    while queue and total < size:
        p = queue.popleft()
        t = total_of(block | {p})
        if t > size:
            continue   # overshoot: skip, try the next candidate
        block.add(p)
        total = t
        for q in producers.get(p, []):
            if q not in queued:
                queued.add(q)
                queue.append(q)
    if total < size:
        return None, 'not_enough_producers'
    return block, ''


# ---------------------------------------------------------------- analysis

def _producers(op, candidates: set[int]) -> list[int]:
    """Candidate positions defining what `op` reads: own operands (ins, outs), then region values."""
    own = op_pos(op)
    nested = walk_ops(op, lambda _: True)[:-1]   # post-order: `op` itself is last
    values = list(op.operands) + [v for inner in nested for v in inner.operands]
    found = []
    for v in values:
        p = value_pos(v)
        if p in candidates and p != own and p not in found:
            found.append(p)
    return found


def _data_args(entry_block, data_inputs: list[list[int]] | None) -> set[int]:
    """Indices of the function arguments that are real model inputs.

    torch.export lifts buffers (BatchNorm running stats, causal masks) to arguments placed
    BEFORE the user inputs, so the inputs are the last len(data_inputs) arguments; their
    shapes must match `data_inputs` (export_log.json). None: every argument is an input."""
    from mlir.ir import RankedTensorType

    args = list(entry_block.arguments)
    if data_inputs is None:
        return set(range(len(args)))
    tail = args[len(args) - len(data_inputs):] if data_inputs else []
    shapes = [list(RankedTensorType(a.type).shape) if is_tensor(a) else None for a in tail]
    if len(args) < len(data_inputs) or shapes != [list(s) for s in data_inputs]:
        raise ValueError(f'last {len(data_inputs)} function arguments have shapes {shapes}, '
                         f'not the exported inputs {data_inputs}')
    return set(range(len(args) - len(data_inputs), len(args)))


def _weight_only(body: list, seq: list[int], free: set[int], data_args: set[int], entry_block) -> set[int]:
    """Sequence ops whose every input (incl. values read in regions) comes from tensor constants,
    free ops, other weight-only ops or non-input function arguments."""
    from mlir.ir import BlockArgument

    weights = {p for p, op in enumerate(body[:-1])
               if op.operation.name == 'arith.constant' and is_tensor(op.results[0])}
    found: set[int] = set()
    for p in seq:   # body order: producers are decided first
        ok = True
        for inner in walk_ops(body[p], lambda _: True):
            for v in inner.operands:
                if BlockArgument.isinstance(v) and BlockArgument(v).owner == entry_block:
                    ok = BlockArgument(v).arg_number not in data_args
                else:
                    q = value_pos(v)
                    ok = q == p or q in free or q in weights or q in found
                if not ok:
                    break
            if not ok:
                break
        if ok:
            found.add(p)
    return found


def plan_blocks(code: str, params: BlockParams, data_inputs: list[list[int]] | None = None) -> BlockAnalysis:
    """Every seed's block plan (with signature) and the skip reasons.

    `data_inputs`: shapes of the real model inputs (the last function arguments); the other
    arguments are weights. None: every argument is a model input."""
    from mlir.ir import Context

    with Context():
        module = parse_module(code)
        graph, by_tag = tag_module(module)
        main = public_function(module)
        entry_block = main.regions[0].blocks[0]
        body = list(entry_block.operations)
        stamp_positions(body)
        free = free_positions(body)
        weight_only = _weight_only(body, _sequence(body), free, _data_args(entry_block, data_inputs), entry_block)
        seq = [p for p in _sequence(body) if p not in weight_only]
        candidates = set(seq)

        tags_at: dict[int, list[str]] = {}
        for tag, op in by_tag.items():
            tags_at.setdefault(op_pos(op), []).append(tag)
        closure = {p: _free_closure({p}, body, free) for p in seq}
        producers = {p: _producers(body[p], candidates) for p in seq}

        def block_tags(block: set[int]) -> list[str]:
            covered = set().union(*(closure[p] for p in block))
            return [t for q in covered for t in tags_at.get(q, [])]

        def total_of(block: set[int]) -> int:
            return len(block_tags(block))

        plans, skipped, seen = [], {}, {}
        for seed in seq:
            if not tags_at.get(seed):
                continue
            block, reason = grow(seed, params.size, producers, total_of)
            if block is not None and params.skip_pure_elementwise and not any(
                    'reduction' in graph.ops[t].iterators for t in block_tags(block)):
                block, reason = None, 'pure_elementwise'
            if block is None:
                skipped[reason] = skipped.get(reason, 0) + 1
                continue
            positions = sorted(block)
            key = tuple(positions)
            if key in seen:
                # The seed is in its block and every other op is its ancestor: equal sets need a cycle.
                raise RuntimeError(f'seeds {seen[key]} and {seed} produced the same block {positions}')
            seen[key] = seed
            plans.append(Plan(seed, positions, _signature(body, positions, entry_block)))
        names = {v.name for v in graph.ops.values()}
    return BlockAnalysis(plans, skipped, names, sorted(weight_only))


# ---------------------------------------------------------------- files + manifest

def _non_init_multi_producer_ops(unit_code: str) -> int:
    """Consumers with >= 2 distinct producers, init (outs) edges left out (R4 / A1')."""
    producers: dict[str, set] = {}
    for edge, cls in classify_text(unit_code, backend='bindings').edge_classes:
        if cls != 'init':
            producers.setdefault(edge.consumer, set()).add(edge.producer)
    return sum(len(p) >= 2 for p in producers.values())


def build_blocks(path: str, out_dir: str, params: BlockParams, data_inputs: list[list[int]] | None = None) -> dict:
    """Write one block per distinct signature of `path`; return its manifest entry.
    `data_inputs`: see `plan_blocks`."""
    from rl_autoschedular_v6.fusion.mlir_io import read_mlir

    name = model_name(path)
    if params.eval_set and name in excluded_names(params.eval_set):
        raise EvalModelLeakage(f'{name} is an evaluation model ({params.eval_set}); refusing to build training blocks')

    code = read_mlir(path)
    analysis = plan_blocks(code, params, data_inputs)
    groups: dict[str, list[Plan]] = {}
    for plan in analysis.plans:
        groups.setdefault(plan.signature, []).append(plan)

    blocks, failed, covered = [], [], set()
    for k, (signature, plans) in enumerate(groups.items()):
        record = {'signature': signature, 'weight': len(plans), 'seeds': [p.seed for p in plans],
                  'positions': [p.positions for p in plans]}
        unit_code, errors, used = None, [], None
        for i, plan in enumerate(plans[:EXTRACT_TRIES]):
            try:
                unit_code, used = extract_unit(code, plan.positions), i
                break
            except (UnitSkip, BackendError) as e:
                errors.append(f'{type(e).__name__}: {e}'[:500])
        if unit_code is None:
            failed.append({**record, 'reason': 'extraction_error', 'errors': errors})
            continue
        stats = _unit_stats(unit_code)
        if stats['ops_raw'] != params.size:
            failed.append({**record, 'reason': f'size_mismatch: ops_raw={stats["ops_raw"]} != {params.size}',
                           'extracted_occurrence': used})
            continue
        file_name = f'{name}_block{params.size}_{k}.mlir'
        file_path = os.path.join(out_dir, file_name)
        if os.path.exists(file_path):
            raise FileExistsError(f'{file_path} exists; refusing to overwrite')
        with open(file_path, 'w') as f:
            f.write(unit_code)
        covered.update(stats['op_names'])
        blocks.append({'file': file_name, **record, 'extracted_occurrence': used, **stats,
                       'multi_producer_ops_non_init': _non_init_multi_producer_ops(unit_code)})

    return {
        'source_model': os.path.abspath(path),
        'seeds_reaching_size': len(analysis.plans),
        'distinct_signatures': len(groups),
        'skipped_seeds': analysis.skipped_seeds,
        'data_inputs': data_inputs,
        'weight_only_ops': len(analysis.weight_only),
        'blocks': blocks,
        'failed': failed,
        'blocks_with_multi_producer_op': sum(b['multi_producer_ops_non_init'] > 0 for b in blocks),
        'blocks_with_multi_producer_op_incl_init': sum(b['multi_producer_ops'] > 0 for b in blocks),
        'missing_op_names': sorted(analysis.model_op_names - covered),
    }
