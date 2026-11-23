"""Autoregressive tile probabilities, causality, legality and gradient contracts."""
import importlib
import itertools
import os
import unittest


@unittest.skipUnless(os.getenv('LLVM_BUILD_PATH'), 'Source the mlir environment before agent tests')
class AutoregressiveTileTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        try:
            module = importlib.import_module('rl_autoschedular_v6.actions.tiling')
        except ModuleNotFoundError as error:
            if error.name != 'rl_autoschedular_v6.actions.tiling':
                raise
            module = None
        self.assertIsNotNone(module, 'The autoregressive tile head has not been implemented')
        self.Head = module.TilingHead
        self.Distribution = module.TilingDistribution
        torch.manual_seed(17)
        torch.set_num_threads(1)

    def build(self, batch=2, loops=4, choices=4):
        torch = self.torch
        head = self.Head(6, loops, choices, hidden_size=11, token_embedding_size=5)
        context = torch.randn(batch, 6)
        mask = torch.ones(batch, loops, choices, dtype=torch.bool)
        count = torch.full((batch,), loops, dtype=torch.long)
        return head, context, mask, count

    def test_later_choices_depend_on_prefix_without_future_token_leakage(self):
        torch = self.torch
        head, context, mask, count = self.build(batch=1)
        dist = head(context, mask, count)
        first = torch.tensor([[0, 1, 2, 1]])
        changed_prefix = torch.tensor([[2, 1, 2, 1]])
        changed_future = torch.tensor([[0, 1, 3, 3]])
        a = dist.conditional_logits(first)
        b = dist.conditional_logits(changed_prefix)
        c = dist.conditional_logits(changed_future)
        self.assertTrue(torch.equal(a[:, 0], b[:, 0]))
        self.assertFalse(torch.allclose(a[:, 1], b[:, 1]))
        self.assertTrue(torch.equal(a[:, :3], c[:, :3]))

    def test_joint_probability_normalizes_and_teacher_forcing_matches_conditionals(self):
        torch = self.torch
        head, context, mask, count = self.build(batch=1, loops=2, choices=2)
        tokens = torch.tensor(list(itertools.product(range(2), repeat=2)))
        dist = head(context.expand(4, -1), mask.expand(4, -1, -1), count.expand(4))
        log_p, entropy = dist.log_prob_and_entropy(tokens)
        logits = dist.conditional_logits(tokens)
        manual = torch.distributions.Categorical(logits=logits)
        self.assertTrue(torch.allclose(log_p, manual.log_prob(tokens).sum(-1)))
        self.assertTrue(torch.allclose(entropy, manual.entropy().sum(-1)))
        self.assertAlmostEqual(log_p.exp().sum().item(), 1., places=6)
        exact_entropy = -(log_p.exp() * log_p).sum()
        self.assertTrue(torch.allclose((log_p.exp() * entropy).sum(), exact_entropy))

    def test_sampling_masks_illegal_tiles_and_forces_padding_to_zero(self):
        torch = self.torch
        head, context, mask, count = self.build(batch=32)
        mask[:, :, 1] = False
        count[:] = 2
        dist = head(context, mask, count)
        for greedy in (False, True):
            tokens = dist.sample(greedy=greedy)
            self.assertEqual(tokens.dtype, torch.long)
            self.assertEqual(tuple(tokens.shape), (32, 4))
            self.assertFalse((tokens[:, :2] == 1).any())
            self.assertTrue((tokens[:, 2:] == 0).all())
            self.assertTrue(torch.isfinite(dist.log_prob(tokens)).all())

    def test_padding_has_zero_probability_and_entropy_contribution(self):
        torch = self.torch
        head, context, mask, count = self.build(batch=2)
        count.zero_()
        dist = head(context, mask, count)
        tokens = dist.sample()
        log_p, entropy = dist.log_prob_and_entropy(tokens)
        self.assertTrue((tokens == 0).all())
        self.assertTrue(torch.equal(log_p, torch.zeros(2)))
        self.assertTrue(torch.equal(entropy, torch.zeros(2)))

    def test_illegal_tokens_have_no_probability_and_gradients_reach_prefix_embedding(self):
        torch = self.torch
        head, context, mask, count = self.build(batch=2)
        mask[:, 0, 3] = False
        dist = head(context, mask, count)
        bad = torch.zeros(2, 4, dtype=torch.long)
        bad[:, 0] = 3
        self.assertTrue(torch.isneginf(dist.log_prob(bad)).all())
        good = torch.tensor([[1, 2, 0, 2], [2, 1, 2, 0]])
        loss = -dist.log_prob(good).mean()
        loss.backward()
        grads = [p.grad for p in head.parameters() if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))
        self.assertGreater(head.token_embedding.weight.grad.abs().sum().item(), 0)

    def test_tiling_actions_reject_the_independent_policy_interface(self):
        torch = self.torch
        from rl_autoschedular_v6.actions import Tiling, TiledParallelization, TiledFusion
        from rl_autoschedular_v6.utils.config import Config
        cfg = Config()
        logits = torch.zeros(2, cfg.max_num_loops, cfg.num_tile_sizes + 1)
        legacy = torch.distributions.Categorical(logits=logits)
        tokens = torch.zeros(2, cfg.max_num_loops, dtype=torch.long)
        for action in (Tiling, TiledParallelization, TiledFusion):
            with self.subTest(action=action.symbol):
                with self.assertRaises(TypeError):
                    action.distribution(logits.flatten(1))
                with self.assertRaises(TypeError):
                    action.distribution_stats(legacy, tokens, None)
                with self.assertRaises(TypeError):
                    action.sample(legacy, legacy, torch.tensor([2, 2]), False, False)

    def test_uniform_exploration_uses_the_same_sequential_distribution(self):
        torch = self.torch
        from rl_autoschedular_v6.actions import Tiling, TiledParallelization, TiledFusion
        from rl_autoschedular_v6.utils.config import Config
        cfg = Config()
        mask = torch.zeros(3, cfg.max_num_loops, cfg.num_tile_sizes + 1, dtype=torch.bool)
        mask[:, :, 0] = True
        mask[:, :, 2] = True
        counts = torch.tensor([0, 1, 2])
        logits = torch.zeros_like(mask, dtype=torch.float32).masked_fill(~mask, -torch.inf).flatten(1)
        for action in (Tiling, TiledParallelization, TiledFusion):
            with self.subTest(action=action.symbol):
                distribution = action.uniform_distribution(logits, counts)
                self.assertIsInstance(distribution, self.Distribution)
                tokens = distribution.sample()
                log_p, entropy = action.distribution_stats(distribution, tokens, None)
                expected = counts.float() * torch.log(torch.tensor(2.))
                torch.testing.assert_close(log_p, -expected)
                torch.testing.assert_close(entropy, expected)
                active = torch.arange(cfg.max_num_loops)[None, :] < counts[:, None]
                self.assertTrue((tokens[~active] == 0).all())


if __name__ == '__main__':
    unittest.main()
