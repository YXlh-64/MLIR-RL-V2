"""Multi-producer Tiled Fusion (fusion.multi_producer_tf): selection, Env hook, transform, features, logging."""

from types import SimpleNamespace

import pytest

from conftest import needs_ast_dumper
from rl_autoschedular_v6.fusion import multi_tf
from rl_autoschedular_v6.fusion.config import FusionConfig

# (fixture, consumer, TF parameters: tile = 2**(p-1), so 4 -> 8, 5 -> 16) -> producers in fusion order (nearest the consumer first)
CASES = {
    ('diamond_ew', 'operation_2', (4, 5)): [('operation_1', 1), ('operation_0', 0)],
    ('matmul_fill_bias', 'operation_2', (4, 5, 0)): [('operation_1', 2), ('operation_0', 0)],   # fill (outs) + relu (ins)
}


def _bench(name):
    from rl_autoschedular_v6.benchmarks import Benchmarks
    benchs = Benchmarks(is_training=True)
    return benchs, [b.bench_name for b in benchs.data].index(name)


def _state_of(env, benchs, idx, tag):
    state = env.reset(benchs, idx)
    while state.operation_tag != tag:
        state = env.get_next_op_state(state)
    return state


def _parents_of_tags(module) -> dict[str, list[str]]:
    """{tag: [names of all ancestors]} for every tagged op."""
    from rl_autoschedular_v6.fusion.views import walk_ops
    found = {}
    for op in walk_ops(module, lambda o: 'tag' in o.attributes):
        tag, chain, parent = str(op.attributes['tag']).strip('"'), [], op.parent
        while parent is not None and parent.name != 'builtin.module':
            chain.append(parent.name)
            parent = parent.parent
        found[tag] = chain
    return found


def _unused(module, tag: str) -> bool:
    from rl_autoschedular_v6.fusion.views import walk_ops
    ops = walk_ops(module, lambda o: str(o.attributes['tag']).strip('"') == tag if 'tag' in o.attributes else False)
    return all(len(list(r.uses)) == 0 for op in ops for r in op.results)


@needs_ast_dumper
def test_flag_off_is_v5():
    from rl_autoschedular_v6.actions import TiledFusion
    from rl_autoschedular_v6.env import Env
    benchs, idx = _bench('diamond_ew')
    env = Env()
    state = _state_of(env, benchs, idx, 'operation_2')
    action = TiledFusion([4, 5], state)
    stepped = env.step(state, action)
    assert str(action) == 'TPF(operation_1;8,16)' and 'multi_producers' not in action.extras
    assert action.multi_producers is None and action.tf_mode == 'primary_only'
    assert stepped.operation_features.producers == [('operation_1_operation_2', 1)]


@needs_ast_dumper
@pytest.mark.parametrize('fixture,consumer,tiles', list(CASES))
def test_all_producers_fused(fixture, consumer, tiles, monkeypatch):
    from mlir.ir import Context, Module
    from rl_autoschedular_v6 import env as env_module
    from rl_autoschedular_v6.actions import TiledFusion
    from rl_autoschedular_v6.fusion.check import check_equivalent

    monkeypatch.setattr(env_module, 'load_fusion_config', lambda: FusionConfig(multi_producer_tf=True))
    benchs, idx = _bench(fixture)
    env = env_module.Env()
    state = _state_of(env, benchs, idx, consumer)
    action = TiledFusion(list(tiles), state)
    stepped = env.step(state, action)
    expected = CASES[(fixture, consumer, tiles)]

    # decision + features
    assert not stepped.terminal and action.tf_mode == 'all_fused' and action.multi_producers == expected
    fused = {f'{tag}_{consumer}' for tag, _ in expected}
    assert {t for t, _ in stepped.operation_features.producers} == fused
    assert [i for _, i in stepped.operation_features.producers] == sorted(i for _, i in expected)
    bench = env.benchmark_data
    for tag, _ in expected:
        clone = bench.operations[f'{tag}_{consumer}']
        assert clone.consumers[0][0] == consumer and clone.producers == []
        assert len(clone.pre_actions) == 1                       # implicit tiling recorded per producer
        assert tag not in bench.operation_tags                   # single consumer: original removed
    assert str(action).startswith(f'TPF({"+".join(t for t, _ in expected)};')

    # IR: every producer inside the consumer's forall, output unchanged
    with Context():
        module = Module.parse(benchs[idx].code)
        action.apply(module)
        parents = _parents_of_tags(module)
        dead = {tag: _unused(module, tag) for tag, _ in expected}
        transformed = str(module)
    for tag in fused:
        assert 'scf.forall' in parents[tag], parents
    assert all(dead.values()), dead                              # originals left dead (as v5 TF), DCE'd when lowered
    ok, err = check_equivalent(benchs[idx].code, transformed)
    assert ok, err


@needs_ast_dumper
def test_fallback_to_primary(monkeypatch):
    from rl_autoschedular_v6 import env as env_module
    from rl_autoschedular_v6.actions import TiledFusion

    monkeypatch.setattr(env_module, 'load_fusion_config', lambda: FusionConfig(multi_producer_tf=True))
    monkeypatch.setattr(multi_tf, 'dry_run', lambda *a: False)
    benchs, idx = _bench('diamond_ew')
    env = env_module.Env()
    state = _state_of(env, benchs, idx, 'operation_2')
    action = TiledFusion([4, 5], state)
    stepped = env.step(state, action)
    assert action.tf_mode == 'fallback_primary' and action.multi_producers is None
    assert str(action) == 'TPF(operation_1;8,16)'                # exactly the v5 TF
    assert stepped.operation_features.producers == [('operation_1_operation_2', 1)]
    assert sum(action.tf_stats['dropped'].values()) == 1


@needs_ast_dumper
def test_from_str_round_trip(monkeypatch):
    from rl_autoschedular_v6 import env as env_module
    from rl_autoschedular_v6.actions import ActionSpace, TiledFusion

    monkeypatch.setattr(env_module, 'load_fusion_config', lambda: FusionConfig(multi_producer_tf=True))
    benchs, idx = _bench('diamond_ew')
    env = env_module.Env()
    state = _state_of(env, benchs, idx, 'operation_2')
    action = TiledFusion([4, 5], state)
    env.step(state, action)
    again = ActionSpace.action_from_str(state, str(action))
    assert again.multi_producers == action.multi_producers and str(again) == str(action)


def _feats(producers):
    return SimpleNamespace(producers=producers)


def test_linked_producers_are_left_out():
    """c reads p (primary), q and r; q is a producer of p, so q is left out; r is independent."""
    bench = SimpleNamespace(operations={'p': _feats([('q', 0)]), 'q': _feats([]), 'r': _feats([])},
                            operation_tags=['q', 'r', 'p', 'c'])
    state = SimpleNamespace(operation_features=_feats([('q', 0), ('r', 1), ('p', 2)]),
                            producer_tag='p', producer_operand_idx=2, operation_tag='c')
    selected, linked, multi_use = multi_tf.select(state, bench)
    assert selected == [('p', 2), ('r', 1)] and linked == [('q', 0)] and multi_use == []
    assert multi_tf.fusion_order(selected, bench) == [('p', 2), ('r', 1)]
    # r also used by another op (or returned): left out as multi-use
    selected, linked, multi_use = multi_tf.select(state, bench, {'r': {'c', 'func.return'}, 'q': {'p', 'c'}})
    assert selected == [('p', 2)] and multi_use == [('q', 0), ('r', 1)] and linked == []


def test_outcomes_follow_rewards():
    from rl_autoschedular_v6.actions import TiledFusion

    def tf(mode, stats):
        action = TiledFusion.__new__(TiledFusion)   # bare object, as unpickling builds it
        action.tf_mode, action.tf_stats = mode, stats
        return action
    other = SimpleNamespace(sub_actions=[])
    a = tf('all_fused', {'fused': {'init': 1}, 'left_out': {}})
    b = tf('fallback_primary', {'dropped': {'epilogue': 1}, 'left_out': {'green': 1}})
    c = tf('primary_only', {})
    # apply order = reversed(history): [a, other] (failed at a), then [other, b], then [c]
    history = [[c], [other, b], [a, other]]
    rewards = [-5.0, 0.0, 0.0, 0.0, 0.3]
    found = [o for _, o in multi_tf.tf_outcomes(history, rewards, False)]
    assert found == ['failed:all_fused', 'fallback_primary', 'primary_only']
    assert [o for _, o in multi_tf.tf_outcomes([[other, a]], [-5.0, 0.0], False)] == ['not_applied']
    assert [o for _, o in multi_tf.tf_outcomes(history, rewards, True)] == ['timeout'] * 3
    summary = multi_tf.iteration_summary([history], [rewards], [False])
    assert summary['tf_actions'] == 3
    assert summary['outcomes'] == {'failed:all_fused': 1, 'fallback_primary': 1, 'primary_only': 1}
    assert summary['extras_fused_by_class'] == {'init': 1}
    assert summary['extras_dropped_by_class'] == {'epilogue': 1}
    assert summary['extras_left_out_by_class'] == {'green': 1}
    assert summary['extras_fused_per_tf'] == {'0': 2, '1': 1}


def test_flag_in_module_flags():
    assert 'multi_producer_tf' in FusionConfig.MODULE_FLAGS
    assert not FusionConfig().multi_producer_tf and FusionConfig(multi_producer_tf=True).any_enabled


@needs_ast_dumper
def test_multi_use_extra_is_left_out(monkeypatch):
    """diamond_ew with p1 also returned: p1 (extra) is left out, TF stays the v5 one on p2."""
    from rl_autoschedular_v6 import env as env_module
    from rl_autoschedular_v6.actions import TiledFusion
    from rl_autoschedular_v6.state import extract_bench_features_from_code
    from conftest import fixture_text

    t = 'tensor<64x128xf32>'
    code = (fixture_text('diamond_ew')
            .replace(f'-> ({t}, i64) attributes', f'-> ({t}, {t}, i64) attributes')
            .replace(f'return %c, %delta : {t}, i64', f'return %c, %p1, %delta : {t}, {t}, i64'))
    bench = extract_bench_features_from_code('diamond_returned', code, 1)
    monkeypatch.setattr(env_module, 'load_fusion_config', lambda: FusionConfig(multi_producer_tf=True))
    env = env_module.Env()
    state = _state_of(env, [bench], 0, 'operation_2')
    action = TiledFusion([4, 5], state)
    env.step(state, action)
    assert action.tf_mode == 'primary_only' and action.multi_producers is None
    assert str(action) == 'TPF(operation_1;8,16)'
    assert sum(action.tf_stats['left_out_multi_use'].values()) == 1
