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


# Weight-only ops. %var is a lifted buffer (BatchNorm running var), %x the real input.
# Positions: 0 cst, 1 e1, 2 e (free) | 3 a = var + eps, 4 s = sqrt(a), 5 r = 1/s (weight-only)
#            | 6 h0 = relu(x), 7 h1 = h0 * r (broadcast), 8 h2 = relu(h1), 9 h3 = h2 + h0
BN_CHAIN = """#id = affine_map<(d0, d1) -> (d0, d1)>
#row = affine_map<(d0, d1) -> (d1)>
#v = affine_map<(d0) -> (d0)>
module {
  func.func @main(%var: tensor<64xf32>, %x: tensor<32x64xf32>) -> tensor<32x64xf32> {
    %cst = arith.constant 1.000000e-05 : f32
    %e1 = tensor.empty() : tensor<64xf32>
    %e = tensor.empty() : tensor<32x64xf32>
    %a = linalg.generic {indexing_maps = [#v, #v], iterator_types = ["parallel"]} ins(%var : tensor<64xf32>) outs(%e1 : tensor<64xf32>) {
    ^bb0(%i: f32, %o: f32):
      %r = arith.addf %i, %cst : f32
      linalg.yield %r : f32
    } -> tensor<64xf32>
    %s = linalg.generic {indexing_maps = [#v, #v], iterator_types = ["parallel"]} ins(%a : tensor<64xf32>) outs(%e1 : tensor<64xf32>) {
    ^bb0(%i: f32, %o: f32):
      %r = math.sqrt %i : f32
      linalg.yield %r : f32
    } -> tensor<64xf32>
    %rs = linalg.generic {indexing_maps = [#v, #v], iterator_types = ["parallel"]} ins(%s : tensor<64xf32>) outs(%e1 : tensor<64xf32>) {
    ^bb0(%i: f32, %o: f32):
      %one = arith.constant 1.000000e+00 : f32
      %r = arith.divf %one, %i : f32
      linalg.yield %r : f32
    } -> tensor<64xf32>
    %h0 = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]} ins(%x : tensor<32x64xf32>) outs(%e : tensor<32x64xf32>) {
    ^bb0(%i: f32, %o: f32):
      %r = arith.maximumf %i, %cst : f32
      linalg.yield %r : f32
    } -> tensor<32x64xf32>
    %h1 = linalg.generic {indexing_maps = [#id, #row, #id], iterator_types = ["parallel", "parallel"]} ins(%h0, %rs : tensor<32x64xf32>, tensor<64xf32>) outs(%e : tensor<32x64xf32>) {
    ^bb0(%i: f32, %w: f32, %o: f32):
      %r = arith.mulf %i, %w : f32
      linalg.yield %r : f32
    } -> tensor<32x64xf32>
    %h2 = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]} ins(%h1 : tensor<32x64xf32>) outs(%e : tensor<32x64xf32>) {
    ^bb0(%i: f32, %o: f32):
      %r = arith.maximumf %i, %cst : f32
      linalg.yield %r : f32
    } -> tensor<32x64xf32>
    %h3 = linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = ["parallel", "parallel"]} ins(%h2, %h0 : tensor<32x64xf32>, tensor<32x64xf32>) outs(%e : tensor<32x64xf32>) {
    ^bb0(%i: f32, %j: f32, %o: f32):
      %r = arith.addf %i, %j : f32
      linalg.yield %r : f32
    } -> tensor<32x64xf32>
    return %h3 : tensor<32x64xf32>
  }
}
"""


def test_weight_only_ops_are_block_inputs(tmp_path):
    analysis = plan_blocks(BN_CHAIN, BlockParams(size=3), data_inputs=[[32, 64]])
    assert analysis.weight_only == [3, 4, 5]
    assert {p.seed: p.positions for p in analysis.plans} == {8: [6, 7, 8], 9: [6, 8, 9]}
    assert analysis.skipped_seeds == {'not_enough_producers': 2}            # h0, h1 (r is not a producer)

    path = tmp_path / 'bn_chain.mlir'
    path.write_text(BN_CHAIN)
    entry = build_blocks(str(path), str(tmp_path), BlockParams(size=3), [[32, 64]])
    assert entry['weight_only_ops'] == 3 and entry['failed'] == []
    block = next(b for b in entry['blocks'] if [6, 7, 8] in b['positions'])
    code = (tmp_path / block['file']).read_text()
    assert block['ops_raw'] == 3 and 'math.sqrt' not in code                # the chain is not in the block...
    assert 'func.func @main(%arg0: tensor<32x64xf32>, %arg1: tensor<64xf32>)' in code   # ...its result is an argument


def test_without_input_shapes_every_argument_is_data():
    analysis = plan_blocks(BN_CHAIN, BlockParams(size=3))
    assert analysis.weight_only == []
    assert any(4 in p.positions for p in analysis.plans)                    # sqrt takes a slot


def test_input_shapes_must_match_the_last_arguments():
    with pytest.raises(ValueError, match='not the exported inputs'):
        plan_blocks(BN_CHAIN, BlockParams(size=3), data_inputs=[[1, 3, 224, 224]])
