"""Learned producer-subset TF (fusion.learned_subset_tf): config, candidates, observation, network, log pi,
actions (string round trip, history), applied IR and outputs, random mode, row E configs.

The switch-off checks (network, observations, seeded samples, action strings vs v5) are in
test_regression_v5.py. Every test here turns the switch on through `learned_subset.load_fusion_config`,
the one name all hooks read.
"""

import json
from types import SimpleNamespace

import pytest
import torch

from conftest import REPO, needs_ast_dumper
from rl_autoschedular_v6.fusion import learned_subset
from rl_autoschedular_v6.fusion.config import FusionConfig
from rl_autoschedular_v6.fusion.learned_subset import EDGE_CLASSES, SubsetParams, build_candidates

CONFIG_DIR = REPO / 'config' / 'fusion'


def use(monkeypatch, mode='learned', **params) -> FusionConfig:
    cfg = FusionConfig(learned_subset_tf=mode, learned_subset_params=params)
    monkeypatch.setattr(learned_subset, 'load_fusion_config', lambda: cfg)
    return cfg


def _bench(name):
    from rl_autoschedular_v6.benchmarks import Benchmarks
    benchs = Benchmarks(is_training=True)
    return benchs, [b.bench_name for b in benchs.data].index(name)


def _state_of(env, benchs, idx, tag):
    state = env.reset(benchs, idx)
    while state.operation_tag != tag:
        state = env.get_next_op_state(state)
    return state


# ------------------------------------------------------------------------------------------------- config

def test_off_by_default():
    cfg = FusionConfig()
    assert cfg.learned_subset_tf == 'off' and not cfg.any_enabled
    assert 'learned_subset_tf' not in FusionConfig.MODULE_FLAGS


@pytest.mark.parametrize('section', [
    {'learned_subset_tf': 'maybe'},
    {'learned_subset_tf': 'learned', 'learned_subset_params': {'k': 4}},
    {'learned_subset_tf': 'learned', 'learned_subset_params': {'max_candidates': 0}},
    {'learned_subset_tf': 'learned', 'learned_subset_params': {'max_candidates': True}},
    {'learned_subset_tf': 'learned', 'learned_subset_params': {'include_init_candidates': 'yes'}},
    {'learned_subset_tf': 'learned', 'learned_subset_params': {'linked_rule': 'nearest'}},
    {'learned_subset_tf': 'learned', 'learned_subset_params': {'empty_subset': 'allow'}},
    {'learned_subset_tf': 'learned', 'learned_subset_params': {'on_transform_failure': 'fallback'}},
    {'learned_subset_tf': 'learned', 'multi_producer_tf': True},
    {'learned_subset_tf': 'random', 'producer_select': True},
    {'learned_subset_tf': 'learned', 'tile_guard': True},
    {'learned_subset_params': {'unknown': 1}},          # params are validated even with the switch off
])
def test_invalid_configs_rejected(section):
    with pytest.raises(ValueError):
        FusionConfig.from_dict(section)


def test_settings(monkeypatch):
    use(monkeypatch, 'random', max_candidates=3)
    s = learned_subset.active()
    assert s.mode == 'random' and s.k == 3 and not s.learned and s.params.include_init_candidates


# --------------------------------------------------------------------------------------------- candidates

class _Op(SimpleNamespace):
    def copy(self):
        return self


def _synthetic(producers_of: dict, consumer_producers: list, order: list):
    bench = SimpleNamespace(operations={t: _Op(producers=p, nested_loops=[]) for t, p in producers_of.items()},
                            operation_tags=order)
    return bench, _Op(producers=consumer_producers)


def _cls(classes):
    return lambda consumer, producer, operand: classes.get(operand, 'green')


def test_order_exclusions_and_k_cap():
    # c reads b (operand 2), a (0), d (1), e (3), f (4); parse order differs from operand order
    bench, c = _synthetic({'a': [], 'b': [], 'd': [], 'e': [], 'f': []},
                          [('b', 2), ('a', 0), ('d', 1), ('e', 3), ('f', 4)], ['a', 'b', 'd', 'e', 'f', 'c'])
    users = {'d': {'c', 'func.return'}}               # d also returned: multi_use
    cs = build_candidates(c, 'c', bench, SubsetParams(max_candidates=2), users, _cls({4: 'init'}))
    assert cs.tags() == ['a', 'b'] and cs.raw == 5 and cs.pool == 4
    assert cs.excluded['multi_use'] == ('green',) and cs.excluded['over_k'] == ('green', 'init')
    no_init = build_candidates(c, 'c', bench, SubsetParams(max_candidates=8, include_init_candidates=False),
                               users, _cls({4: 'init'}))
    assert no_init.tags() == ['a', 'b', 'e'] and no_init.excluded['init'] == ('init',)


def test_linked_rules():
    # c reads q (0), p (1), r (2); q is a producer of p (linked pair), r is independent
    bench, c = _synthetic({'p': [('q', 0)], 'q': [], 'r': []}, [('q', 0), ('p', 1), ('r', 2)], ['q', 'p', 'r', 'c'])
    greedy = build_candidates(c, 'c', bench, SubsetParams(max_candidates=4), {}, _cls({}))
    assert greedy.tags() == ['q', 'r'] and greedy.linked_pairs == 1 and greedy.excluded['linked'] == ('green',)
    drop = build_candidates(c, 'c', bench, SubsetParams(max_candidates=4, linked_rule='drop_linked'), {}, _cls({}))
    assert drop.tags() == ['r'] and len(drop.excluded['linked']) == 2


def test_fusion_order_nearest_first():
    cands = [learned_subset.Candidate('a', 0, 'green', 1, None), learned_subset.Candidate('b', 1, 'green', 3, None)]
    assert learned_subset.fusion_order(cands) == [('b', 1), ('a', 0)]


@needs_ast_dumper
@pytest.mark.parametrize('fixture,consumer,params,tags,classes,excluded', [
    ('diamond_ew', 'operation_2', {}, ['operation_0', 'operation_1'], ['green', 'green'], {}),
    ('diamond_ew', 'operation_2', {'max_candidates': 1}, ['operation_0'], ['green'], {'over_k': ('green',)}),
    ('matmul_fill_bias', 'operation_2', {}, ['operation_0', 'operation_1'], ['partial', 'init'], {}),
    ('matmul_fill_bias', 'operation_2', {'include_init_candidates': False}, ['operation_0'], ['partial'],
     {'init': ('init',)}),
])
def test_candidates_on_fixtures(monkeypatch, fixture, consumer, params, tags, classes, excluded):
    from rl_autoschedular_v6.env import Env
    use(monkeypatch, **params)
    benchs, idx = _bench(fixture)
    state = _state_of(Env(), benchs, idx, consumer)
    cs = state.fusion_candidates
    assert cs.tags() == tags and [c.edge_class for c in cs.candidates] == classes
    for reason, value in excluded.items():
        assert cs.excluded[reason] == value
    assert (state.producer_tag, state.producer_operand_idx) == (cs.candidates[0].tag, cs.candidates[0].operand)


@needs_ast_dumper
def test_multi_use_excluded_on_residual_stack(monkeypatch):
    """h1 = r1 + h0: h0 also feeds the first matmul (multi_use), r1 only feeds h1."""
    from conftest import fixture_features
    from rl_autoschedular_v6.env import Env
    use(monkeypatch)
    bench = fixture_features('residual_stack')
    env = Env()
    state = env.reset([bench], 0)
    found = {}
    while state is not None:
        found[state.operation_tag] = state.fusion_candidates
        state = env.get_next_op_state(state)
    # Two kinds of ops have 2 producers, one of them multi_use (h_{k-1} feeds both m_k and h_k):
    # the adds h_k = r_k + h_{k-1} (left: r_k, green) and the matmuls m_k = h_{k-1} @ W_k outs(fill) (left: the fill, init).
    hits = [t for t, cs in found.items() if cs.raw == 2 and cs.excluded['multi_use']]
    assert hits, {t: (cs.raw, cs.tags(), cs.excluded) for t, cs in found.items()}
    assert all(len(found[t].candidates) == 1 for t in hits)
    kinds = sorted(found[t].candidates[0].edge_class for t in hits)
    assert kinds == ['green'] * 3 + ['init'] * 3, kinds


# ------------------------------------------------------------------------------------- observation, model

@needs_ast_dumper
def test_observation_slots_and_padding(monkeypatch):
    from rl_autoschedular_v6.env import Env
    from rl_autoschedular_v6.fusion.subset_observation import CandidateProducers
    from rl_autoschedular_v6.observation import ActionMask, Observation, ProducerOpFeatures
    use(monkeypatch, max_candidates=4)
    benchs, idx = _bench('diamond_ew')
    state = _state_of(Env(), benchs, idx, 'operation_2')
    assert ProducerOpFeatures not in Observation.active_parts()
    obs = Observation.from_state(state)
    assert obs.shape[1] == Observation.cumulative_sizes()[-1]
    valid, class_id, operand_id, feats = CandidateProducers.split(Observation.get_part(obs, CandidateProducers))
    assert valid.tolist() == [[True, True, False, False]]
    assert class_id[0, :2].tolist() == [EDGE_CLASSES.index('green')] * 2 and operand_id[0, :2].tolist() == [0, 1]
    assert feats[0, 2:].abs().sum() == 0
    from rl_autoschedular_v6.actions import ActionSpace, TiledFusion
    mask = Observation.get_part(obs, ActionMask)[0]
    tf = ActionSpace.action_number(TiledFusion)
    tf_mask = mask[ActionSpace.cumulative_mask_sizes()[tf]:ActionSpace.cumulative_mask_sizes()[tf + 1]]
    assert tf_mask[-4:].tolist() == [True, True, False, False]


def test_shapes_and_parameter_count(monkeypatch):
    from rl_autoschedular_v6.model import HiearchyModel
    from rl_autoschedular_v6.observation import LS, Observation, OpFeatures
    from rl_autoschedular_v6.utils.config import Config
    k, cfg = 3, Config()
    obs_off = Observation.cumulative_sizes()[-1]
    params_off = sum(p.numel() for p in HiearchyModel().parameters())
    use(monkeypatch, max_candidates=k)
    slot = 1 + len(EDGE_CLASSES) + LS + OpFeatures.size()
    obs_on = Observation.cumulative_sizes()[-1]
    # ProducerOpFeatures -> K slots; + K history bits per step; + K mask entries
    assert obs_on == obs_off - OpFeatures.size() + k * slot + cfg.truncate * k + k
    model = HiearchyModel()
    d = cfg.transformer_d_model
    extra_embeddings = 2 * (len(EDGE_CLASSES) * d + LS * d)             # policy + value encoders
    extra_history_inputs = 2 * 512 * cfg.truncate * k                   # first layer of policy backbone + value net
    head = (2 * d * d + d) + (d + 1)
    assert sum(p.numel() for p in model.parameters()) == params_off + extra_embeddings + extra_history_inputs + head


@needs_ast_dumper
@pytest.mark.parametrize('mode', ['learned', 'random'])
def test_log_pi_is_tiles_plus_valid_bernoullis(monkeypatch, mode):
    from torch.distributions import Bernoulli
    from rl_autoschedular_v6.actions import ActionSpace, TiledFusion
    from rl_autoschedular_v6.env import Env
    from rl_autoschedular_v6.model import HiearchyModel
    from rl_autoschedular_v6.observation import Observation
    from rl_autoschedular_v6.utils.config import Config
    use(monkeypatch, mode, max_candidates=4)
    benchs, idx = _bench('diamond_ew')
    state = _state_of(Env(), benchs, idx, 'operation_2')
    torch.manual_seed(0)
    model = HiearchyModel()
    assert hasattr(model.policy_model, 'subset_head') == (mode == 'learned')
    obs = Observation.from_state(state).repeat(64, 1)
    dist = model.policy_model(obs)[1 + ActionSpace.action_number(TiledFusion)]
    if mode == 'random':
        assert torch.equal(dist.bit_logits[:, :2], torch.zeros(64, 2))           # bits ignore the network
    loops = Config().max_num_loops
    for greedy in (False, True):
        index = TiledFusion.sample(dist, None, None, False, greedy)
        bits = index[:, loops:]
        assert bits[:, 2:].sum() == 0                                             # invalid slots never fused
        log_p, entropy = TiledFusion.distribution_stats(dist, index, None)
        expected_lp = dist.tiles.log_prob(index[:, :loops]).sum(-1)
        expected_h = dist.tiles.entropy().sum(-1)
        if mode == 'learned':
            bern = Bernoulli(logits=dist.bit_logits[:, :2])
            expected_lp = expected_lp + bern.log_prob(bits[:, :2].float()).sum(-1)
            expected_h = expected_h + bern.entropy().sum(-1)
        assert torch.allclose(log_p, expected_lp, atol=1e-5) and torch.allclose(entropy, expected_h, atol=1e-5)
    if mode == 'random':
        share = TiledFusion.sample(dist, None, None, False, False)[:, loops:loops + 2].float().mean()
        assert 0.25 < share < 0.75


def test_forbid_empty_subset_is_normalized(monkeypatch):
    from rl_autoschedular_v6.fusion.subset_action import TFSubsetDistribution
    use(monkeypatch, empty_subset='forbid', max_candidates=3)
    s = learned_subset.active()
    loops, tiles = 2, 1
    logits = torch.cat((torch.zeros(1, loops * (tiles + 1)), torch.tensor([[0.3, -1.2, -torch.inf]])), dim=1)
    dist = TFSubsetDistribution(logits, s, loops, tiles)
    total = sum(dist._bits_log_prob(torch.tensor([[a, b, 0]])).exp() for a, b in ((1, 0), (0, 1), (1, 1)))
    assert torch.allclose(total, torch.ones(1), atol=1e-5)
    samples = torch.cat([dist._sample_bits() for _ in range(200)])
    assert (samples.sum(-1) > 0).all() and samples[:, 2].sum() == 0


# ---------------------------------------------------------------------------------- actions, IR, outputs

def _parents_of_tags(module) -> dict[str, list[str]]:
    from rl_autoschedular_v6.fusion.views import walk_ops
    found = {}
    for op in walk_ops(module, lambda o: 'tag' in o.attributes):
        tag, chain, parent = str(op.attributes['tag']).strip('"'), [], op.parent
        while parent is not None and parent.name != 'builtin.module':
            chain.append(parent.name)
            parent = parent.parent
        found[tag] = chain
    return found


@needs_ast_dumper
@pytest.mark.parametrize('fixture,consumer,tiles,bits,expected', [
    ('diamond_ew', 'operation_2', [4, 5], [1, 1, 0, 0], [('operation_1', 1), ('operation_0', 0)]),
    ('diamond_ew', 'operation_2', [4, 5], [1, 0, 0, 0], [('operation_0', 0)]),
    ('diamond_ew', 'operation_2', [4, 5], [0, 1, 0, 0], [('operation_1', 1)]),
    ('matmul_fill_bias', 'operation_2', [4, 5, 0], [1, 1, 0, 0], [('operation_1', 2), ('operation_0', 0)]),
])
def test_applied_ir_fuses_exactly_the_chosen_producers(monkeypatch, fixture, consumer, tiles, bits, expected):
    from mlir.ir import Context, Module
    from rl_autoschedular_v6.actions import ActionSpace, TiledFusion
    from rl_autoschedular_v6.env import Env
    from rl_autoschedular_v6.fusion.check import check_equivalent
    use(monkeypatch, max_candidates=4)
    benchs, idx = _bench(fixture)
    env = Env()
    state = _state_of(env, benchs, idx, consumer)
    action = TiledFusion(tiles, state, subset_bits=bits)
    assert isinstance(action, TiledFusion) and action.multi_producers == expected and action.subset_bits == bits
    assert action.tf_mode == 'learned' and sum(action.tf_stats['subset_fused'].values()) == len(expected)
    assert str(action).startswith(f'TPF({"+".join(t for t, _ in expected)};')

    # string round trip (same subset, same bits)
    again = ActionSpace.action_from_str(state, str(action))
    assert again.multi_producers == action.multi_producers and again.subset_bits == bits and str(again) == str(action)

    # history: the bits of this TF in its own slot
    from rl_autoschedular_v6.utils.config import Config
    history = TiledFusion.action_history([action])[-Config().truncate * 4:].reshape(Config().truncate, 4)
    assert history[0].tolist() == bits and history[1:].sum() == 0

    stepped = env.step(state, action)
    assert not stepped.terminal
    fused = {f'{tag}_{consumer}' for tag, _ in expected}
    assert {t for t, _ in stepped.operation_features.producers} == fused

    with Context():
        module = Module.parse(benchs[idx].code)
        action.apply(module)
        parents = _parents_of_tags(module)
        transformed = str(module)
    for tag in fused:
        assert 'scf.forall' in parents[tag], parents
    not_chosen = {c.tag for c in state.fusion_candidates.candidates} - {t for t, _ in expected}
    assert not any(f'{tag}_{consumer}' in parents for tag in not_chosen)      # no clone of a skipped candidate
    ok, err = check_equivalent(benchs[idx].code, transformed)
    assert ok, err


@needs_ast_dumper
def test_empty_subset_is_tp(monkeypatch):
    from rl_autoschedular_v6.actions import TiledFusion, TiledParallelization
    from rl_autoschedular_v6.env import Env
    use(monkeypatch)
    benchs, idx = _bench('diamond_ew')
    state = _state_of(Env(), benchs, idx, 'operation_2')
    action = TiledFusion([4, 5], state, subset_bits=[0, 0, 0, 0])
    assert type(action) is TiledParallelization and action.from_empty_subset and str(action) == 'TP(8,16)'


@needs_ast_dumper
def test_action_by_index_splits_tiles_and_bits(monkeypatch):
    from rl_autoschedular_v6.actions import ActionSpace, TiledFusion
    from rl_autoschedular_v6.env import Env
    use(monkeypatch, max_candidates=4)
    benchs, idx = _bench('diamond_ew')
    state = _state_of(Env(), benchs, idx, 'operation_2')
    sizes = ActionSpace.cumulative_params_sizes()
    tf = ActionSpace.action_number(TiledFusion)
    index = torch.zeros(sizes[-1], dtype=torch.long)
    index[0] = tf
    tf_part = [4, 5] + [0] * (TiledFusion.params_size() - 4 - 2) + [0, 1, 0, 0]
    index[sizes[tf]:sizes[tf + 1]] = torch.tensor(tf_part)
    action = ActionSpace.action_by_index(index, state)
    assert isinstance(action, TiledFusion) and action.multi_producers == [('operation_1', 1)]


def test_iteration_summary_counts_classes_and_failures():
    from rl_autoschedular_v6.actions import TiledFusion

    def tf(fused, skipped):
        action = TiledFusion.__new__(TiledFusion)
        action.subset_bits, action.sub_actions = [1], []
        action.tf_stats = {'subset_fused': fused, 'subset_skipped': skipped}
        return action
    empty_tp = SimpleNamespace(sub_actions=[], from_empty_subset=True)
    a, b = tf({'green': 2}, {'init': 1}), tf({'init': 1}, {})
    history = [[a], [b], [empty_tp]]              # applied as: empty_tp, b (fails), a
    rewards = [0.0, -5.0, 0.3]
    s = learned_subset.iteration_summary([history], [rewards], [False])
    assert s['subset_tf_actions'] == 2 and s['subset_outcomes'] == {'failed': 1, 'ok': 1}
    assert s['subset_empty_as_tp'] == {'ok': 1}
    assert s['subset_fused_by_class'] == {'green': 2, 'init': 1} and s['subset_skipped_by_class'] == {'init': 1}
    assert s['subset_failure_rate_by_class'] == {'green': 0.0, 'init': 1.0}
    assert s['subset_size_per_tf'] == {'1': 1, '2': 1}


# ---------------------------------------------------------------------------------------- row E configs

ROWS_E = {'E': 'learned', 'E_rand': 'random'}


def _load(name):
    return json.loads((CONFIG_DIR / name).read_text())


def test_row_e_configs():
    params = set()
    for row in ROWS_E:
        for suffix, prefuse in (('', True), ('_eval_raw', False), ('_eval_prefused', True)):
            cfg = _load(f'blocks7_{row}{suffix}.json')
            fusion = FusionConfig.from_dict(cfg['fusion'])
            assert fusion.learned_subset_tf == ROWS_E[row] and fusion.prefuse == prefuse
            assert not fusion.multi_producer_tf and not fusion.producer_select and not fusion.tile_guard
            params.add(SubsetParams.from_dict(fusion.learned_subset_params))
    assert len(params) == 1                     # E and E_rand (train + both evals) share every subset parameter


@pytest.mark.parametrize('row', ROWS_E)
def test_row_e_differs_from_c_only_in_flags_tags_and_results_dir(row):
    def strip(cfg):
        cfg = dict(cfg)
        cfg['fusion'] = {k: v for k, v in cfg['fusion'].items()
                         if k not in ('multi_producer_tf', 'learned_subset_tf', 'learned_subset_params')}
        return {k: v for k, v in cfg.items() if k not in ('tags', 'results_dir')}
    for suffix in ('', '_eval_raw', '_eval_prefused'):
        e, c = _load(f'blocks7_{row}{suffix}.json'), _load(f'blocks7_C{suffix}.json')
        assert strip(e) == strip(c), suffix
        assert e['results_dir'] == c['results_dir'].replace('blocks7_C', f'blocks7_{row}')
    train = _load(f'blocks7_{row}.json')
    assert train['nb_iterations'] == 1200 and train['seed'] == 42
    assert train['results_dir'] == f'/scratch/mh8826/fusion_runs/blocks7_{row}'
