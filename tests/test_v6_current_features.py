"""Current transformed features must reach V6's operation encoder."""

import unittest

import torch

from rl_autoschedular_v6.actions import Interchange, Tiling
from rl_autoschedular_v6.env import Env
from rl_autoschedular_v6.model import TransformerEmbedding
from rl_autoschedular_v6.observation import NumLoops, Observation, OpFeatures
from rl_autoschedular_v6.state import (
    BenchmarkFeatures, IteratorType, NestedLoopFeatures, OperationFeatures,
    OperationType,
)
from rl_autoschedular_v6.utils.config import Config


def make_benchmark():
    features = OperationFeatures(
        operation_name='linalg.matmul',
        operation_type=OperationType.Matmul,
        op_count={'+': 1, '-': 0, '*': 1, '/': 0, 'exp': 0},
        load_data=[['%i', '%j'], ['%j']],
        store_data=[['%i']],
        nested_loops=[
            NestedLoopFeatures('%i', 0, 64, 1, IteratorType.Parallel),
            NestedLoopFeatures('%j', 0, 32, 1, IteratorType.Reduction),
        ],
        producers=[], consumers=[], vectorizable=True, pre_actions=[],
    )
    return BenchmarkFeatures('matmul_test', '', ['op0'], {'op0': features}, 100)


class CurrentFeaturesTests(unittest.TestCase):
    def setUp(self):
        self.benchmark = make_benchmark()
        self.env = Env()
        self.initial = self.env.reset([self.benchmark], 0)

    def test_interchanged_loop_and_access_order_reach_observation(self):
        action = Interchange([1, 0], self.initial, process_params=False)
        transformed = self.env.step(self.initial, action)
        current = transformed.operation_features
        encoded = OpFeatures.from_state(transformed)

        torch.testing.assert_close(encoded, OpFeatures._from_features(current))
        self.assertFalse(torch.equal(encoded, OpFeatures.from_state(self.initial)))
        loop_offset = len(OperationType)
        load_offset = loop_offset + 2 * Config().max_num_loops
        access = encoded[load_offset:load_offset + (
            Config().max_num_stores_loads * Config().max_num_load_store_dim
            * Config().max_num_loops
        )].reshape(Config().max_num_stores_loads,
                   Config().max_num_load_store_dim, Config().max_num_loops)
        # The first load's %i/%j dimensions now address loop columns 1/0.
        torch.testing.assert_close(access[0, :2, :2],
                                   torch.tensor([[0., 1.], [1., 0.]]))

    def test_tiling_updates_encoder_bounds_without_changing_original_snapshot(self):
        original = self.initial.original_operation_features.copy()
        action = Tiling([8, 4], self.initial, process_params=False)
        transformed = self.env.step(self.initial, action)

        torch.testing.assert_close(
            OpFeatures.from_state(transformed),
            OpFeatures._from_features(transformed.operation_features),
        )
        self.assertFalse(torch.equal(OpFeatures.from_state(self.initial),
                                     OpFeatures.from_state(transformed)))
        self.assertEqual([loop.upper_bound for loop in transformed.operation_features.nested_loops],
                         [8, 4])
        self.assertEqual(transformed.original_operation_features, original)
        self.assertEqual(self.initial.operation_features, original)
        self.assertEqual(self.benchmark.operations['op0'], original)

    def test_transformer_summary_and_loop_tokens_receive_current_features(self):
        transformed = self.env.step(
            self.initial, Tiling([8, 4], self.initial, process_params=False))
        observations = Observation.from_states([self.initial, transformed])
        embedding = TransformerEmbedding().eval()
        summaries = []
        loops = []
        handles = [
            embedding.summary_proj.register_forward_pre_hook(
                lambda _module, args: summaries.append(args[0].detach().clone())),
            embedding.loop_proj.register_forward_pre_hook(
                lambda _module, args: loops.append(args[0].detach().clone())),
        ]
        try:
            with torch.inference_mode():
                result = embedding(observations)
        finally:
            for handle in handles:
                handle.remove()

        expected = torch.stack([
            OpFeatures._from_features(self.initial.operation_features),
            OpFeatures._from_features(transformed.operation_features),
        ])
        torch.testing.assert_close(summaries[0], expected)
        offset = len(OperationType)
        torch.testing.assert_close(loops[0][:, :, 0],
                                   expected[:, offset:offset + Config().max_num_loops])
        torch.testing.assert_close(Observation.get_part(observations, NumLoops),
                                   torch.tensor([2., 2.]))
        self.assertEqual(result.shape, (2, embedding.output_size))
        self.assertTrue(torch.isfinite(result).all())
        # History is appended after the encoded features. Test the encoder itself.
        self.assertFalse(torch.allclose(result[0, :Config().transformer_d_model],
                                        result[1, :Config().transformer_d_model]))


if __name__ == '__main__':
    unittest.main()
