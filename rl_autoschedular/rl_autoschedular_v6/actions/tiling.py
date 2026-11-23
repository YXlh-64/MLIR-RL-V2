"""Tiling action for MLIR loop transformations.

The action, recurrent policy head and joint distribution share one sequential
tile decoder for learned sampling, greedy inference and uniform exploration.
"""

from rl_autoschedular_v6.state import OperationState
from rl_autoschedular_v6.transforms import transform_tile
from typing import Optional

from rl_autoschedular_v6.utils.config import Config
from .base import Action
import torch
import math
from torch import nn
from torch.distributions import Categorical, Distribution


class TilingHead(nn.Module):
    """Initialize autoregressive tile decoding from the encoded policy state."""

    def __init__(self, input_size, max_loops, num_choices, hidden_size=128,
                 token_embedding_size=32):
        super().__init__()
        if any(not isinstance(n, int) or isinstance(n, bool) or n < 1 for n in
               (input_size, max_loops, num_choices, hidden_size, token_embedding_size)):
            raise ValueError('Tile decoder dimensions must be positive integers')
        self.max_loops = max_loops
        self.num_choices = num_choices
        self.state_projection = nn.Linear(input_size, hidden_size)
        self.token_embedding = nn.Embedding(num_choices + 1, token_embedding_size)
        self.loop_embedding = nn.Embedding(max_loops, token_embedding_size)
        self.recurrent = nn.GRUCell(2 * token_embedding_size, hidden_size)
        self.output = nn.Linear(hidden_size, num_choices)

    def forward(self, context, mask=None, num_loops=None):
        return TilingDistribution(self, context, mask, num_loops)


class TilingDistribution(Distribution):
    """Joint tile probabilities evaluated by replaying recorded prefixes.

    A head supplies learned conditional logits. Uniform exploration supplies
    zero logits to the same decoder. Entropy sums conditional entropies along
    a prefix; averaging over policy-sampled prefixes estimates joint entropy.
    """
    arg_constraints = {}

    def __init__(self, head, context, mask=None, num_loops=None, *,
                 max_loops=None, num_choices=None):
        if context.ndim != 2:
            raise ValueError('Tile context must have shape [batch, features]')
        self.head, self.context = head, context
        self.max_loops = head.max_loops if head is not None else max_loops
        self.num_choices = head.num_choices if head is not None else num_choices
        if any(not isinstance(n, int) or isinstance(n, bool) or n < 1
               for n in (self.max_loops, self.num_choices)):
            raise ValueError('Tile distribution dimensions must be positive integers')
        batch = context.shape[0]
        if num_loops is None:
            num_loops = torch.full((batch,), self.max_loops, device=context.device, dtype=torch.long)
        self.num_loops = torch.as_tensor(num_loops, device=context.device).reshape(batch).long()
        if ((self.num_loops < 0) | (self.num_loops > self.max_loops)).any():
            raise ValueError('Loop count exceeds tile decoder dimensions')
        self.active = torch.arange(self.max_loops, device=context.device)[None, :] < self.num_loops[:, None]
        if mask is None:
            mask = torch.ones(batch, self.max_loops, self.num_choices, device=context.device, dtype=torch.bool)
        mask = torch.as_tensor(mask, device=context.device, dtype=torch.bool).reshape(
            batch, self.max_loops, self.num_choices)
        padding = torch.zeros_like(mask)
        padding[:, :, 0] = True
        self.mask = torch.where(self.active[:, :, None], mask, padding)
        if not self.mask.any(-1).all():
            raise ValueError('Every active loop needs at least one legal tile token')
        super().__init__(batch_shape=torch.Size([batch]), event_shape=torch.Size([self.max_loops]),
                         validate_args=False)

    def with_constraints(self, mask, num_loops):
        return type(self)(self.head, self.context, mask, num_loops,
                          max_loops=self.max_loops, num_choices=self.num_choices)

    def _decode(self, tokens=None, greedy=False):
        batch = self.context.shape[0]
        if tokens is not None:
            if tokens.shape != (batch, self.max_loops):
                raise ValueError('Tile tokens must have shape [batch, max_loops]')
            if tokens.dtype != torch.long or tokens.device != self.context.device:
                raise ValueError('Tile tokens must be int64 on the context device')
            if ((tokens < 0) | (tokens >= self.num_choices)).any():
                raise ValueError('Tile token outside the configured vocabulary')
        hidden = self.head.state_projection(self.context).tanh() if self.head is not None else None
        previous = torch.full((batch,), self.num_choices, device=self.context.device, dtype=torch.long)
        logits, choices = [], []
        for dimension in range(self.max_loops):
            if self.head is None:
                conditional = self.context.new_zeros(batch, self.num_choices)
            else:
                depth = torch.full_like(previous, dimension)
                inputs = torch.cat((self.head.token_embedding(previous), self.head.loop_embedding(depth)), -1)
                proposed = self.head.recurrent(inputs, hidden)
                hidden = torch.where(self.active[:, dimension, None], proposed, hidden)
                conditional = self.head.output(hidden)
            conditional = conditional.masked_fill(~self.mask[:, dimension], -torch.inf)
            # Only preceding tokens affect this dimension's learned logits.
            if tokens is not None:
                choice = tokens[:, dimension]
            elif greedy:
                choice = conditional.argmax(-1)
            else:
                choice = Categorical(logits=conditional).sample()
            logits.append(conditional)
            choices.append(choice)
            previous = choice
        return torch.stack(logits, 1), torch.stack(choices, 1)

    @torch.no_grad()
    def sample(self, sample_shape=torch.Size(), *, greedy=False):
        if sample_shape:
            raise ValueError('Tile decoding uses an explicit context batch, not sample_shape')
        return self._decode(greedy=greedy)[1]

    def conditional_logits(self, tokens):
        return self._decode(tokens)[0]

    def log_prob_and_entropy(self, tokens):
        conditionals = Categorical(logits=self.conditional_logits(tokens))
        return conditionals.log_prob(tokens).sum(-1), conditionals.entropy().sum(-1)

    def log_prob(self, value):
        return self.log_prob_and_entropy(value)[0]

    def entropy(self):
        return self.log_prob_and_entropy(self.sample())[1]


class Tiling(Action):
    """Loop tiling with an autoregressive tile-size policy."""

    symbol = 'T'

    parameters: list[int]

    def __init__(
        self,
        parameters: list[int],
        state: Optional[OperationState] = None,
        /, *,
        process_params: bool = True,
        **extras
    ):
        if state and process_params:
            # Case where parameters need processing

            tile_sizes = []
            for param, loop in zip(parameters, state.operation_features.nested_loops):
                if param == 0:
                    tile_sizes.append(0)
                else:
                    ts = 2 ** (param - 1)
                    assert loop.upper_bound % ts == 0 and loop.upper_bound != ts, \
                        f'Tiling parameter {param} is not a factor of loop upper bound {loop.upper_bound}'
                    tile_sizes.append(ts)
            parameters = tile_sizes
        super().__init__(parameters, state, **extras)

    @classmethod
    def params_size(cls):
        return Config().max_num_loops

    @classmethod
    def network_output_size(cls):
        """Candidate-grid width used by the fixed action-mask layout."""
        return Config().max_num_loops * (Config().num_tile_sizes + 1)

    @classmethod
    def history_size(cls):
        return Config().truncate * Config().max_num_loops * (Config().num_tile_sizes + 1)

    @classmethod
    def action_mask(cls, state: OperationState):
        mask = torch.zeros((Config().max_num_loops, Config().num_tile_sizes + 1), dtype=torch.bool)
        mask[:, 0] = True
        for i, loop in enumerate(state.operation_features.nested_loops):
            ts_count = cls.__get_tiles_count(loop.upper_bound)
            mask[i, :ts_count] = True

        return mask.reshape(-1)

    @classmethod
    def action_history(cls, seq):
        history = torch.zeros((Config().truncate, Config().max_num_loops, Config().num_tile_sizes + 1))
        for i, action in enumerate(seq):
            if not isinstance(action, Tiling):
                continue

            for j, param in enumerate(action.parameters):
                if param == 0:
                    history[i, j, 0] = 1
                else:
                    assert param > 0 and (param & (param - 1) == 0), f'Expected tile size to be a positive power of 2, found {param}'
                    ts_index = int(math.log2(param)) + 1
                    assert ts_index < history.size(2), f'Overflow of tile size, max size is {2 ** (Config().num_tile_sizes - 1)} found {param}'
                    history[i, j, ts_index] = 1

        return history.reshape(-1)

    @classmethod
    def distribution(cls, distribution):
        if not isinstance(distribution, TilingDistribution):
            raise TypeError('Tiling requires the sequential TilingDistribution from TilingHead')
        return distribution

    @classmethod
    def uniform_distribution(cls, logits, num_loops):
        cfg = Config()
        mask = logits.reshape(-1, cfg.max_num_loops, cfg.num_tile_sizes + 1).isfinite()
        return TilingDistribution(None, logits, mask, num_loops,
                                  max_loops=cfg.max_num_loops, num_choices=cfg.num_tile_sizes + 1)

    @classmethod
    def distribution_stats(cls, distribution, index, eps_distribution, eps=None):
        if eps is not None:
            raise ValueError('Mix whole-action epsilon probabilities through ActionSpace')
        return cls.distribution(distribution).log_prob_and_entropy(index)

    @classmethod
    def sample(cls, distribution, eps_distribution, num_loops, uniform, greedy):
        distribution = cls.distribution(distribution)
        if uniform:
            if greedy:
                raise ValueError('Cannot sample uniformly and greedily together')
            return cls.distribution(eps_distribution).sample()
        return distribution.sample(greedy=greedy)

    def _apply_ready(self, module):
        transform_tile(module, self.operation_tag, self.parameters)

    def update_features(self, operation_features):
        # A tiled operation loses its producers outside the tiling loop
        operation_features.producers = []

        new_operation_features = operation_features.copy()
        for nested_loop, tile_size in zip(new_operation_features.nested_loops, self.parameters):
            if tile_size == 0:
                continue
            nested_loop.upper_bound = tile_size

        return new_operation_features

    @staticmethod
    def __get_tiles_count(ub: int) -> int:
        """Get the number of tiling candidates for a given loop upper bound.

        Args:
            ub: The loop upper bound.

        Returns:
            The number of candidates.
        """
        for i in range(Config().num_tile_sizes):
            ts = 2 ** i
            if ub % ts != 0 or ub == ts:
                return i + 1
        return Config().num_tile_sizes + 1
