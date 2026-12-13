"""V5-style independent tile probabilities, masks and gradient contracts."""
import itertools
import os
import unittest


@unittest.skipUnless(os.getenv('LLVM_BUILD_PATH'), 'Source the mlir environment before agent tests')
class IndependentTileTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        from rl_autoschedular_v6.actions import Tiling, TiledParallelization, TiledFusion
        from rl_autoschedular_v6.utils.config import Config
        self.actions = (Tiling, TiledParallelization, TiledFusion)
        self.cfg = Config()
        torch.manual_seed(17)
        torch.set_num_threads(1)

    def build(self, batch=2, active=2):
        torch = self.torch
        raw = torch.randn(batch, self.cfg.max_num_loops,
                          self.cfg.num_tile_sizes + 1, requires_grad=True)
        mask = torch.zeros_like(raw, dtype=torch.bool)
        mask[:, :, 0] = True
        mask[:, :active, 1] = True
        return raw, mask, raw.masked_fill(~mask, -torch.inf)

    def test_all_tiling_actions_use_independent_categorical_distributions(self):
        torch = self.torch
        _, _, logits = self.build()
        for action in self.actions:
            with self.subTest(action=action.symbol):
                dist = action.distribution(logits.flatten(1))
                self.assertIsInstance(dist, torch.distributions.Categorical)
                self.assertEqual(tuple(dist.batch_shape), (2, self.cfg.max_num_loops))

    def test_joint_probability_normalizes_and_statistics_sum_independent_dimensions(self):
        torch = self.torch
        _, _, logits = self.build(batch=1)
        tokens = torch.zeros(4, self.cfg.max_num_loops, dtype=torch.long)
        tokens[:, :2] = torch.tensor(list(itertools.product(range(2), repeat=2)))
        for action in self.actions:
            with self.subTest(action=action.symbol):
                dist = action.distribution(logits.expand(4, -1, -1).flatten(1))
                log_p, entropy = action.distribution_stats(dist, tokens, None)
                torch.testing.assert_close(log_p, dist.log_prob(tokens).sum(-1))
                torch.testing.assert_close(entropy, dist.entropy().sum(-1))
                self.assertAlmostEqual(log_p.exp().sum().item(), 1., places=6)
                exact_entropy = -(log_p.exp() * log_p).sum()
                torch.testing.assert_close(entropy, exact_entropy.expand_as(entropy))

    def test_changing_one_dimension_does_not_change_other_tile_probabilities(self):
        torch = self.torch
        _, _, logits = self.build(batch=1)
        changed = logits.detach().clone()
        changed[:, 0, 1] += 8
        for action in self.actions:
            with self.subTest(action=action.symbol):
                first = action.distribution(logits.flatten(1))
                second = action.distribution(changed.flatten(1))
                self.assertFalse(torch.equal(first.probs[:, 0], second.probs[:, 0]))
                torch.testing.assert_close(first.probs[:, 1:], second.probs[:, 1:], atol=0, rtol=0)
                # The odds for dimension 1 stay the same for either dimension-0 choice.
                tokens = torch.zeros(4, self.cfg.max_num_loops, dtype=torch.long)
                tokens[:, :2] = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
                dist = action.distribution(logits.expand(4, -1, -1).flatten(1))
                log_p, _ = action.distribution_stats(dist, tokens, None)
                torch.testing.assert_close(log_p[1] - log_p[0], log_p[3] - log_p[2])

    def test_sampling_greedy_and_uniform_respect_masks_and_padding(self):
        torch = self.torch
        _, mask, logits = self.build(batch=32)
        counts = torch.full((32,), 2, dtype=torch.long)
        uniform_logits = torch.zeros_like(logits).masked_fill(~mask, -torch.inf)
        for action in self.actions:
            with self.subTest(action=action.symbol):
                dist = action.distribution(logits.flatten(1))
                uniform = action.uniform_distribution(uniform_logits.flatten(1), counts)
                for greedy, explore in ((False, False), (True, False), (False, True)):
                    tokens = action.sample(dist, uniform, counts, explore, greedy)
                    self.assertEqual(tokens.dtype, torch.long)
                    self.assertEqual(tuple(tokens.shape), (32, self.cfg.max_num_loops))
                    self.assertTrue(mask.gather(-1, tokens.unsqueeze(-1)).all())
                    self.assertTrue((tokens[:, 2:] == 0).all())
                    if greedy:
                        torch.testing.assert_close(tokens, logits.argmax(-1))

    def test_padding_contributes_zero_log_probability_and_entropy(self):
        torch = self.torch
        _, _, logits = self.build(active=0)
        tokens = torch.zeros(2, self.cfg.max_num_loops, dtype=torch.long)
        for action in self.actions:
            with self.subTest(action=action.symbol):
                dist = action.distribution(logits.flatten(1))
                log_p, entropy = action.distribution_stats(dist, tokens, None)
                torch.testing.assert_close(log_p, torch.zeros(2), atol=0, rtol=0)
                torch.testing.assert_close(entropy, torch.zeros(2), atol=0, rtol=0)

    def test_illegal_tiles_have_zero_probability_and_active_logits_receive_gradients(self):
        torch = self.torch
        for action in self.actions:
            with self.subTest(action=action.symbol):
                raw, _, logits = self.build()
                dist = action.distribution(logits.flatten(1))
                tokens = torch.zeros(2, self.cfg.max_num_loops, dtype=torch.long)
                tokens[:, 0] = 2
                self.assertTrue(torch.isneginf(dist.log_prob(tokens).sum(-1)).all())
                tokens[:, 0] = 1
                log_p, _ = action.distribution_stats(dist, tokens, None)
                (-log_p.mean()).backward()
                self.assertTrue(torch.isfinite(raw.grad).all())
                self.assertTrue((raw.grad[:, :2].abs().sum(-1) > 0).all())
                self.assertTrue((raw.grad[:, 2:] == 0).all())

    def test_uniform_exploration_uses_legal_mask_including_padded_dimensions(self):
        torch = self.torch
        mask = torch.zeros(3, self.cfg.max_num_loops, self.cfg.num_tile_sizes + 1,
                           dtype=torch.bool)
        mask[:, :, 0] = True
        counts = torch.tensor([0, 1, 2])
        for row, count in enumerate(counts):
            mask[row, :count, 1] = True
        logits = torch.zeros_like(mask, dtype=torch.float32).masked_fill(~mask, -torch.inf).flatten(1)
        for action in self.actions:
            with self.subTest(action=action.symbol):
                distribution = action.uniform_distribution(logits, counts)
                self.assertIsInstance(distribution, torch.distributions.Categorical)
                tokens = distribution.sample()
                log_p, entropy = action.distribution_stats(distribution, tokens, None)
                expected = counts.float() * torch.log(torch.tensor(2.))
                torch.testing.assert_close(log_p, -expected)
                torch.testing.assert_close(entropy, expected)
                active = torch.arange(self.cfg.max_num_loops)[None, :] < counts[:, None]
                self.assertTrue((tokens[~active] == 0).all())
                # V5 derives padding legality from the mask rather than num_loops.
                same_mask = action.uniform_distribution(logits, torch.zeros_like(counts))
                torch.testing.assert_close(distribution.probs, same_mask.probs, atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
