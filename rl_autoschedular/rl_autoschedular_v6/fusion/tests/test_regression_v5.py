"""MUST FIX 3: v6 with the fusion layer off behaves exactly like v5.

Compares, for v5 and v6: extracted features (fixtures and a few real blocks),
the full `Benchmarks` load (test config, `fusion: {}`), and the action masks of
every op's initial state and of the state after a Tiling step.
"""

import importlib
import os

import pytest
import torch

from conftest import FIXTURE_NAMES, fixture_path, needs_ast_dumper

PACKAGES = ('rl_autoschedular_v5', 'rl_autoschedular_v6')
REAL_BLOCKS = ['bert_block_1017', 'whisper_base_block_195', 'add_112_112_14_15']
REAL_DIR = '/scratch/mh8826/data/ops_and_blocks'


def plain(bench) -> dict:
    """Package-independent view of a BenchmarkFeatures (enums -> values, actions -> str)."""
    return {
        'name': bench.bench_name, 'code': bench.code, 'tags': bench.operation_tags, 'root': bench.root_exec_time,
        'ops': {tag: {
            'name': op.operation_name, 'type': op.operation_type.value, 'op_count': op.op_count,
            'load': op.load_data, 'store': op.store_data,
            'loops': [(l.arg, l.lower_bound, l.upper_bound, l.step, l.iterator_type.value) for l in op.nested_loops],
            'producers': op.producers, 'consumers': op.consumers, 'vectorizable': op.vectorizable,
            'pre_actions': [str(a) for a in op.pre_actions],
        } for tag, op in bench.operations.items()},
    }


def features(package: str, name: str, path: str) -> dict:
    state = importlib.import_module(f'{package}.state')
    return plain(state.extract_bench_features_from_file(name, path, 1000))


def load_benchmarks(package: str):
    return importlib.import_module(f'{package}.benchmarks').Benchmarks(is_training=True)


def all_masks(package: str, benchs) -> list[torch.Tensor]:
    env_module = importlib.import_module(f'{package}.env')
    actions = importlib.import_module(f'{package}.actions')
    env, masks = env_module.Env(), []
    for idx in range(len(benchs)):
        state = env.reset(benchs, idx)
        while state is not None:
            masks.append(actions.ActionSpace.action_mask(state))
            loops = state.operation_features.nested_loops
            params = [1 if i == next((j for j, l in enumerate(loops) if l.upper_bound > 1), -1) else 0
                      for i in range(len(loops))]
            masks.append(actions.ActionSpace.action_mask(env.step(state, actions.Tiling(params, state))))
            state = env.get_next_op_state(state)
    return masks


@needs_ast_dumper
@pytest.mark.parametrize('name', FIXTURE_NAMES)
def test_fixture_features_identical(name):
    v5, v6 = (features(p, name, fixture_path(name)) for p in PACKAGES)
    assert v5 == v6


@needs_ast_dumper
@pytest.mark.parametrize('name', REAL_BLOCKS)
def test_real_block_features_identical(name):
    path = os.path.join(REAL_DIR, f'{name}.mlir')
    if not os.path.isfile(path):
        pytest.skip(f'{path} not available')
    v5, v6 = (features(p, name, path) for p in PACKAGES)
    assert v5 == v6


@needs_ast_dumper
def test_benchmarks_and_action_masks_identical():
    v5, v6 = (load_benchmarks(p) for p in PACKAGES)
    assert [plain(b) for b in v5.data] == [plain(b) for b in v6.data]
    masks5, masks6 = all_masks(PACKAGES[0], v5), all_masks(PACKAGES[1], v6)
    assert len(masks5) == len(masks6) > 0
    assert all(torch.equal(a, b) for a, b in zip(masks5, masks6))


# --- Added 2026-12-03 (learned_subset_tf): the network, observations, seeded samples, action strings and
# --- log-probs of v6 with the fusion layer off equal v5's (v5 model/observation/actions are the reference).

def build_model(package: str):
    torch.manual_seed(0)
    return importlib.import_module(f'{package}.model').HiearchyModel()


def seeded_rollout(package: str, benchs) -> list[tuple]:
    """Every op of every benchmark, sampled with a fixed seed per step: (obs, index, log p, entropy, action str)."""
    env_module = importlib.import_module(f'{package}.env')
    actions = importlib.import_module(f'{package}.actions')
    observation = importlib.import_module(f'{package}.observation')
    model = build_model(package)
    steps = []
    for idx in range(len(benchs)):
        env = env_module.Env()
        state = env.reset(benchs, idx)
        while state is not None:
            obs = observation.Observation.from_state(state)
            torch.manual_seed(1000 + len(steps))
            index, log_p, entropy = model.sample(obs)
            action = actions.ActionSpace.action_by_index(index[0], state)
            steps.append((obs, index, log_p.detach(), entropy.detach(), str(action)))
            next_state = env.step(state, action)
            state = env.get_next_op_state(next_state) if next_state.terminal else next_state
    return steps


def test_network_identical():
    m5, m6 = (build_model(p) for p in PACKAGES)
    s5, s6 = m5.state_dict(), m6.state_dict()
    assert list(s5) == list(s6)
    assert sum(p.numel() for p in m5.parameters()) == sum(p.numel() for p in m6.parameters())
    assert all(torch.equal(s5[k], s6[k]) for k in s5)
    assert not hasattr(m6.policy_model, 'subset_head')


@needs_ast_dumper
def test_observations_samples_and_action_strings_identical():
    from rl_autoschedular_v6.fusion import learned_subset
    from rl_autoschedular_v6.observation import Observation
    assert learned_subset.active() is None and Observation.active_parts() is Observation.parts
    v5, v6 = (load_benchmarks(p) for p in PACKAGES)
    r5, r6 = seeded_rollout(PACKAGES[0], v5), seeded_rollout(PACKAGES[1], v6)
    assert len(r5) == len(r6) > 0
    for (o5, i5, l5, e5, a5), (o6, i6, l6, e6, a6) in zip(r5, r6):
        assert torch.equal(o5, o6) and torch.equal(i5, i6) and a5 == a6
        assert torch.equal(l5, l6) and torch.equal(e5, e6)
