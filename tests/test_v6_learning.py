"""V6 policy/learning contracts using tiny in-memory benchmark features.

These checks never execute a compiler benchmark or launch a training campaign.
The PPO smoke check supplies synthetic terminal rewards after a real scheduling
rollout. Source ``scripts/utils/environment.sh`` before running these tests so
that package imports can find the local MLIR bindings.
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest


ROOT = Path(__file__).resolve().parents[1]

FIXTURE = """
import math
from pathlib import Path
import torch
from rl_autoschedular_v6.actions import ActionSpace, Tiling, TiledParallelization, TiledFusion
from rl_autoschedular_v6.env import Env
from rl_autoschedular_v6.model import HiearchyModel
from rl_autoschedular_v6.observation import Observation
from rl_autoschedular_v6.state import (
    BenchmarkFeatures, IteratorType, NestedLoopFeatures, OperationFeatures, OperationType,
)
from rl_autoschedular_v6.utils.config import Config

torch.set_num_threads(1)
torch.manual_seed(903)

def benchmark(name='matmul', bounds=(8, 16, 4)):
    loops = [NestedLoopFeatures(arg, 0, bound, 1, iterator)
             for arg, bound, iterator in zip(
                 ('%i', '%j', '%k'), bounds,
                 (IteratorType.Parallel, IteratorType.Parallel, IteratorType.Reduction))]
    if len(loops) == 3:
        loads, stores = [['%i', '%k'], ['%k', '%j']], [['%i', '%j']]
    else:
        loads, stores = [['%i', '%j']], [['%i', '%j']]
    features = OperationFeatures(
        'linalg.matmul' if len(loops) == 3 else 'linalg.generic',
        OperationType.Matmul if len(loops) == 3 else OperationType.Generic,
        {'+': 1, '-': 0, '*': 1, '/': 0, 'exp': 0},
        loads, stores, loops, [], [], True, [],
    )
    # Env.reset/step operate on features; no source parsing is required here.
    return BenchmarkFeatures(name, '', ['op'], {'op': features}, 100)

data = [benchmark(), benchmark('generic', (8, 16))]
states = [Env().reset(data, i) for i in range(len(data))]
obs = Observation.from_states(states)
"""


@unittest.skipUnless(os.environ.get('LLVM_BUILD_PATH'), 'MLIR environment not sourced')
class V6LearningContracts(unittest.TestCase):
    def run_case(self, source, **overrides):
        """Use fresh Config singletons and isolate all logger/checkpoint files."""
        with tempfile.TemporaryDirectory(prefix='v6_learning_') as tmp:
            directory = Path(tmp)
            cfg = json.loads((ROOT / 'config/v6/v6_single_operations.json').read_text())
            cfg.update(
                max_num_loops=3,
                max_num_stores_loads=2,
                max_num_load_store_dim=2,
                num_tile_sizes=3,
                transformer_d_model=16,
                transformer_nhead=2,
                transformer_num_layers=1,
                transformer_ffn_dim=32,
                transformer_dropout=0.3,
                order=[['T'], ['NT']],
                truncate=6,
                ppo_batch_size=4,
                ppo_epochs=1,
                normalize_adv='none',
                dask_node_count=0,
                replay_count=0,
                bench_count=2,
                results_dir=str(directory / 'logs'),
                json_file=str(directory / 'unused_baseline.json'),
                eval_json_file=str(directory / 'unused_baseline.json'),
                main_exec_data_file='',
                tags=['tiny_policy_contract_test'],
            )
            cfg.update(overrides)
            config_path = directory / 'config.json'
            config_path.write_text(json.dumps(cfg))
            paths = [str(ROOT), str(ROOT / 'rl_autoschedular'),
                     str(ROOT / 'rl_autoschedular/archived')]
            if os.environ.get('PYTHONPATH'):
                paths.append(os.environ['PYTHONPATH'])
            env = {
                **os.environ,
                'CONFIG_FILE_PATH': str(config_path),
                'PYTHONPATH': os.pathsep.join(paths),
                'CUDA_VISIBLE_DEVICES': '',
                'DASK_NODES': '0',
                'DASK_TRAINING_ONLY': '1',
                'ENABLE_BINDINGS_PROCESS': '0',
                'V6_TEST_DIRECTORY': str(directory),
            }
            result = subprocess.run(
                [sys.executable, '-c', FIXTURE + '\n' + textwrap.dedent(source)],
                cwd=ROOT, env=env, capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_sampling_likelihood_matches_replay_with_training_dropout(self):
        self.run_case("""
            model = HiearchyModel()
            model.train()
            assert model.training
            assert Config().transformer_dropout > 0
            with torch.no_grad():
                actions, sampled_log_p, sampled_entropy = model.sample(obs)
                replayed_log_p, values, replayed_entropy = model(obs, actions)
            torch.testing.assert_close(sampled_log_p, replayed_log_p, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(sampled_entropy, replayed_entropy, atol=1e-6, rtol=1e-6)
            assert model.training, 'Likelihood evaluation must restore the caller model mode'
            assert torch.isfinite(values).all()
            assert actions.shape == (len(data), ActionSpace.cumulative_params_sizes()[-1])
            starts = ActionSpace.cumulative_params_sizes()
            tiling = ActionSpace.action_number(Tiling)
            # The shorter operation has no third loop: its padded token is canonical zero.
            assert actions[1, starts[tiling] + 2] == 0
        """)

    def test_each_tiling_action_has_its_own_v5_dense_head(self):
        self.run_case("""
            model = HiearchyModel()
            heads = [model.policy_model.heads[1 + ActionSpace.action_number(action)]
                     for action in (Tiling, TiledParallelization, TiledFusion)]
            assert all(isinstance(head, torch.nn.Sequential) for head in heads), \
                'Tiling heads must use V5 dense layers rather than recurrent decoders'
            for action, head in zip((Tiling, TiledParallelization, TiledFusion), heads):
                assert [type(layer) for layer in head] == [torch.nn.Linear, torch.nn.ReLU, torch.nn.Linear]
                assert head[0].in_features == head[0].out_features == 512
                assert head[2].out_features == action.network_output_size()
            assert len({id(head) for head in heads}) == 3
            parameter_ids = [{id(p) for p in head.parameters()} for head in heads]
            assert all(not parameter_ids[i].intersection(parameter_ids[j])
                       for i in range(3) for j in range(i))
            assert all(action.params_size() == Config().max_num_loops
                       for action in (Tiling, TiledParallelization, TiledFusion))
        """)

    def test_epsilon_statistics_mix_complete_joint_action_probabilities(self):
        self.run_case("""
            model = HiearchyModel().eval()
            batch = obs.repeat(4, 1)
            policy = model.policy_model(batch)
            uniform = ActionSpace.uniform_distributions(batch)
            index = ActionSpace.sample(batch, policy, uniform, uniform=True)
            policy_log_p, _ = ActionSpace.distributions_stats(policy, index)
            uniform_log_p, _ = ActionSpace.distributions_stats(uniform, index)
            for epsilon in (0.0, 0.2, 0.75, 1.0):
                actual, _ = ActionSpace.distributions_stats(
                    policy, index, eps_distributions=uniform, eps=epsilon)
                if epsilon == 0:
                    expected = policy_log_p
                elif epsilon == 1:
                    expected = uniform_log_p
                else:
                    expected = torch.logaddexp(
                        policy_log_p + math.log1p(-epsilon),
                        uniform_log_p + math.log(epsilon))
                torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
                assert torch.isfinite(actual).all()
        """, order=[])

    def test_epsilon_sampling_records_its_actual_behavior_probability(self):
        self.run_case("""
            model = HiearchyModel()
            model.train()
            for epsilon in (0.0, 0.35, 1.0):
                with torch.no_grad():
                    index, actual, _ = model.sample(obs, eps=epsilon)
                    policy = model.policy_model(obs)
                    uniform = ActionSpace.uniform_distributions(obs)
                    p, _ = ActionSpace.distributions_stats(policy, index)
                    u, _ = ActionSpace.distributions_stats(uniform, index)
                if epsilon == 0:
                    expected = p
                elif epsilon == 1:
                    expected = u
                else:
                    expected = torch.logaddexp(p + math.log1p(-epsilon), u + math.log(epsilon))
                torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
        """, order=[])

    def test_one_real_rollout_and_ppo_update_has_finite_dense_tile_gradients(self):
        self.run_case("""
            from rl_autoschedular_v6.ppo import rollout_benchmarks, ppo_update
            from rl_autoschedular_v6.trajectory import TrajectoryCollector
            model = HiearchyModel()
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            before = {name: value.detach().clone() for name, value in model.named_parameters()}
            with torch.no_grad():
                _, terminal_states, collectors, _ = rollout_benchmarks(data, model, [0, 1], 1)
            assert all(state.terminal for state in terminal_states)
            assert all(len(collector.rewards) == 2 for collector in collectors)
            # Explicit synthetic rewards test optimization mechanics, not compiler speedups.
            for collector in collectors:
                collector.rewards = [0.0, 0.3]
            trajectory = sum(collectors, TrajectoryCollector()).to_trajectory()
            assert len(trajectory) == 4
            assert not trajectory.obs.requires_grad
            assert not trajectory.actions_bev_log_p.requires_grad
            with torch.no_grad():
                ppo_update(trajectory, model, optimizer)
            gradients = [p.grad for p in model.parameters() if p.grad is not None]
            assert gradients and all(torch.isfinite(grad).all() for grad in gradients)
            assert all(torch.isfinite(p).all() for p in model.parameters())
            changed = {name for name, value in model.named_parameters()
                       if not torch.equal(value.detach(), before[name])}
            assert changed, 'PPO must change model parameters'
            tile_head = model.policy_model.heads[1 + ActionSpace.action_number(Tiling)]
            assert isinstance(tile_head, torch.nn.Sequential), 'PPO must train the independent dense tile head'
            prefix = 'policy_model.heads.' + str(1 + ActionSpace.action_number(Tiling)) + '.'
            assert any(name.startswith(prefix) for name in changed), 'Tile parameters did not update'
            assert any(p.grad is not None and torch.isfinite(p.grad).all()
                       and p.grad.abs().sum() > 0 for p in tile_head.parameters())
            # Resume includes Adam's dense-head parameter slots, not only model weights.
            import os
            path = Path(os.environ['V6_TEST_DIRECTORY']) / 'resume.pt'
            torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'step': 1}, path)
            payload = torch.load(path, weights_only=True, map_location='cpu')
            resumed = HiearchyModel()
            resumed.load_state_dict(payload['model'], strict=True)
            resumed_optimizer = torch.optim.Adam(resumed.parameters(), lr=1e-3)
            resumed_optimizer.load_state_dict(payload['optimizer'])
            assert payload['step'] == 1 and resumed_optimizer.state
            for parameter, slots in resumed_optimizer.state.items():
                assert slots['exp_avg'].shape == parameter.shape
                assert slots['exp_avg_sq'].shape == parameter.shape
                assert torch.isfinite(slots['exp_avg']).all()
                assert torch.isfinite(slots['exp_avg_sq']).all()
        """)

    def test_strict_checkpoint_round_trip_preserves_greedy_policy_and_values(self):
        self.run_case("""
            import os
            first = HiearchyModel().eval()
            with torch.no_grad():
                actions, old_log_p, _ = first.sample(obs, greedy=True)
                _, old_values, _ = first(obs, actions)
            checkpoint = Path(os.environ['V6_TEST_DIRECTORY']) / 'model.pt'
            torch.save({'model': first.state_dict()}, checkpoint)
            loaded = HiearchyModel().eval()
            payload = torch.load(checkpoint, weights_only=True, map_location='cpu')
            loaded.load_state_dict(payload['model'], strict=True)
            with torch.no_grad():
                new_actions, new_log_p, _ = loaded.sample(obs, greedy=True)
                _, new_values, _ = loaded(obs, new_actions)
            assert torch.equal(actions, new_actions)
            torch.testing.assert_close(old_log_p, new_log_p, atol=0, rtol=0)
            torch.testing.assert_close(old_values, new_values, atol=0, rtol=0)
        """)

    def test_v5_shapes_load_strictly_but_autoregressive_checkpoint_keys_are_rejected(self):
        self.run_case("""
            from rl_autoschedular_v5.model import HiearchyModel as V5Model
            old = V5Model()
            new = HiearchyModel()
            assert {key: value.shape for key, value in old.state_dict().items()} == \
                   {key: value.shape for key, value in new.state_dict().items()}, \
                   'Current-feature V6 must retain the V5 independent-head architecture'
            new.load_state_dict(old.state_dict(), strict=True)
            checkpoint = dict(new.state_dict())
            prefix = 'policy_model.heads.' + str(1 + ActionSpace.action_number(Tiling)) + '.'
            # Recurrent checkpoints have these names instead of V5 dense-head slots.
            for key in list(checkpoint):
                if key.startswith(prefix):
                    del checkpoint[key]
            checkpoint[prefix + 'state_projection.weight'] = torch.zeros(128, 512)
            checkpoint[prefix + 'token_embedding.weight'] = torch.zeros(5, 32)
            checkpoint[prefix + 'recurrent.weight_ih'] = torch.zeros(384, 64)
            try:
                new.load_state_dict(checkpoint, strict=True)
            except RuntimeError as error:
                assert 'Missing key' in str(error) and 'Unexpected key' in str(error), str(error)
            else:
                raise AssertionError('Autoregressive checkpoint keys must not load into independent-head V6')
        """)


if __name__ == '__main__':
    unittest.main()
