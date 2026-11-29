"""Producer-keeping fixed-size blocks (fusion/blocks.py). Nothing is executed.

residual_stack body positions: 5 h0 | 6 f1, 7 m1, 8 r1, 9 h1 | 10 f2, 11 m2, 12 r2, 13 h2 | 14 f3, 15 m3, 16 r3, 17 h3
(fills are free: cloned in by extract_unit, so a matmul costs 2).
"""

import json
from pathlib import Path

import pytest

from conftest import fixture_path, fixture_text, needs_ast_dumper
from rl_autoschedular_v6.fusion.blocks import BlockParams, build_blocks, grow, plan_blocks
from rl_autoschedular_v6.fusion.classify import classify_text
from rl_autoschedular_v6.fusion.units import EvalModelLeakage
from rl_autoschedular_v6.full_model import _is_timed_main

STACK = 'residual_stack'
PARAMS = BlockParams(size=5)
EXPECTED = {
    9: [5, 7, 8, 9],        # h1
    13: [9, 11, 12, 13],    # h2
    17: [13, 15, 16, 17],   # h3
    12: [8, 9, 11, 12],     # r2
    16: [12, 13, 15, 16],   # r3
    11: [5, 8, 9, 11],      # m2
    15: [9, 12, 13, 15],    # m3
}


@pytest.fixture(scope='module')
def analysis():
    return plan_blocks(fixture_text(STACK), PARAMS)


@pytest.fixture(scope='module')
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp('blocks')
    return out, build_blocks(fixture_path(STACK), str(out), PARAMS)


def test_plans_by_seed(analysis):
    assert {p.seed: p.positions for p in analysis.plans} == EXPECTED
    assert analysis.skipped_seeds == {'not_enough_producers': 3}   # h0, m1, r1


def test_signatures(analysis):
    sig = {p.seed: p.signature for p in analysis.plans}
    assert sig[13] == sig[17] != sig[9]     # h2 == h3 != h1
    assert sig[12] == sig[16]               # r2 == r3
    assert len(set(sig.values())) == 5


def test_written_blocks(built):
    out, entry = built
    assert sorted(b['weight'] for b in entry['blocks']) == [1, 1, 1, 2, 2]
    assert entry['seeds_reaching_size'] == 7 and entry['distinct_signatures'] == 5
    assert entry['failed'] == [] and entry['missing_op_names'] == []
    for b in entry['blocks']:
        code = (out / b['file']).read_text()
        assert _is_timed_main(code)
        assert len(classify_text(code, backend='bindings').graph.ops) == 5 == b['ops_raw']
    assert sorted(p.name for p in out.glob('*.mlir')) == sorted(b['file'] for b in entry['blocks'])
    assert all('_block5_' in b['file'] for b in entry['blocks'])


def test_block_keeps_multi_producer_consumer(built):
    _, entry = built
    block = next(b for b in entry['blocks'] if [9, 11, 12, 13] in b['positions'])
    assert block['multi_producer_ops_non_init'] >= 1          # h2 = add(r2, h1), both inside
    assert entry['blocks_with_multi_producer_op'] >= 1


def test_never_overwrites(built):
    out, _ = built
    with pytest.raises(FileExistsError):
        build_blocks(fixture_path(STACK), str(out), PARAMS)


def test_overshoot_is_skipped():
    """Seed 0 (cost 1) with producers 1 (cost 3) and 2 (cost 1); 2's producer 3 costs 1. Size 3:
    adding 1 would overshoot (4), so it is skipped and 2 then 3 are taken."""
    cost = {0: 1, 1: 3, 2: 1, 3: 1}
    producers = {0: [1, 2], 2: [3]}
    block, reason = grow(0, 3, producers, lambda b: sum(cost[p] for p in b))
    assert (block, reason) == ({0, 2, 3}, '')
    assert grow(0, 4, {0: [2]}, lambda b: sum(cost[p] for p in b)) == (None, 'not_enough_producers')
    assert grow(1, 2, {}, lambda b: sum(cost[p] for p in b)) == (None, 'seed_too_large')


def test_skip_pure_elementwise():
    analysis = plan_blocks(fixture_text(STACK), BlockParams(size=5, skip_pure_elementwise=True))
    assert {p.seed: p.positions for p in analysis.plans} == EXPECTED   # every block has a matmul


def test_leakage_guard(tmp_path):
    eval_set = tmp_path / 'eval_set.json'
    eval_set.write_text(json.dumps({'models': [{'name': STACK, 'file': f'{STACK}_linalg', 'runnable': True,
                                                'reason': '', 'survey': None}]}))
    with pytest.raises(EvalModelLeakage):
        build_blocks(fixture_path(STACK), str(tmp_path), BlockParams(size=5, eval_set=str(eval_set)))
    assert list(tmp_path.glob('*.mlir')) == []


def test_unknown_params_rejected():
    with pytest.raises(ValueError, match='unknown block params'):
        BlockParams.from_dict({'size': 7, 'window': 5})
    assert BlockParams.from_dict({'size': 7}) == BlockParams()


@needs_ast_dumper
def test_block_loads_as_v6_benchmark(built):
    from rl_autoschedular_v6.state import extract_bench_features_from_code
    out, entry = built
    code = Path(out / entry['blocks'][0]['file']).read_text()
    bench = extract_bench_features_from_code('block', code, 1)
    assert len(bench.operation_tags) == 5
