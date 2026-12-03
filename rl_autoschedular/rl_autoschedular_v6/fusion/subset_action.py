"""TF parameters of learned-subset TF (`fusion.learned_subset_tf` on): tile sizes + one fuse bit per slot.

Used only through the guarded hooks of `actions/tiled_fusion.py` and `actions/__init__.py`.

Index layout of TF (switch on):  [tile index per loop (L) | fuse bit per candidate slot (K)].
Logits / mask layout of TF:      [tile logits L * (T + 1) | bit logit per slot (K)]; a masked slot (no
                                 candidate) arrives as -inf and has probability 0 of being fused.

    log pi(TF params) = sum_loops log Categorical(tile) + sum_valid log Bernoulli(bit)
    entropy           = sum_loops H(tile)               + sum_valid H(bit)

Tiles and bits are factorized (both conditioned on the state only). In `random` mode the bits are drawn
with p = 0.5 and their terms are left out of log pi and of the entropy (they do not depend on the
network, so they would only add constants).
`empty_subset = 'forbid'` (decision 3, not the provisional default): the bits are conditioned on
"at least one valid bit": log pi_bits -= log(1 - prod_valid (1 - p_i)); sampling redraws empty rows
(up to `_REDRAWS` times, then the most likely bit is set); the entropy stays the unconditioned one.
"""

import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from rl_autoschedular_v6.fusion.learned_subset import SubsetSettings

_REDRAWS = 64


class TFSubsetDistribution:
    """Joint distribution of TF's tile indices and subset bits (duck-types what ActionSpace needs)."""

    def __init__(self, logits: torch.Tensor, settings: SubsetSettings, num_loops: int, num_tile_sizes: int):
        k = settings.k
        tile_logits, bit_logits = logits[:, :-k], logits[:, -k:]
        self.num_loops = num_loops
        self.tiles = Categorical(logits=tile_logits.reshape(-1, num_loops, num_tile_sizes + 1))
        self.valid = torch.isfinite(bit_logits)
        self.bit_logits = torch.where(self.valid, bit_logits, torch.zeros_like(bit_logits))
        self.learned = settings.learned
        self.forbid_empty = settings.params.empty_subset == 'forbid'

    # --- bits ---
    def _bits_log_prob(self, bits: torch.Tensor) -> torch.Tensor:
        bits = bits.to(self.bit_logits.dtype)
        per_slot = bits * F.logsigmoid(self.bit_logits) + (1 - bits) * F.logsigmoid(-self.bit_logits)
        log_p = (per_slot * self.valid).sum(-1)
        if self.forbid_empty:
            log_none = (F.logsigmoid(-self.bit_logits) * self.valid).sum(-1)       # log prod (1 - p_i)
            any_valid = self.valid.any(-1)
            log_some = torch.log(-torch.expm1(log_none.clamp(max=-1e-7)))           # log (1 - prod (1 - p_i))
            log_p = log_p - torch.where(any_valid, log_some, torch.zeros_like(log_some))
        return log_p

    def _bits_entropy(self) -> torch.Tensor:
        p = torch.sigmoid(self.bit_logits)
        per_slot = -(p * F.logsigmoid(self.bit_logits) + (1 - p) * F.logsigmoid(-self.bit_logits))
        return (per_slot * self.valid).sum(-1)

    def _force_non_empty(self, bits: torch.Tensor) -> torch.Tensor:
        empty = (bits.sum(-1) == 0) & self.valid.any(-1)
        if empty.any():
            best = self.bit_logits.masked_fill(~self.valid, -torch.inf).argmax(-1)
            bits[empty, best[empty]] = 1
        return bits

    def _sample_bits(self) -> torch.Tensor:
        probs = torch.sigmoid(self.bit_logits)
        bits = torch.bernoulli(probs).long() * self.valid
        if self.forbid_empty:
            for _ in range(_REDRAWS):
                empty = (bits.sum(-1) == 0) & self.valid.any(-1)
                if not empty.any():
                    break
                bits[empty] = torch.bernoulli(probs[empty]).long() * self.valid[empty]
            bits = self._force_non_empty(bits)
        return bits

    def _greedy_bits(self) -> torch.Tensor:
        if not self.learned:
            # random mode: the bits are random by definition, also when the tiles are taken greedily (eval)
            return self._sample_bits()
        bits = ((self.bit_logits > 0) & self.valid).long()
        return self._force_non_empty(bits) if self.forbid_empty else bits

    # --- what Action / ActionSpace call ---
    def log_prob(self, index: torch.Tensor) -> torch.Tensor:
        log_p = self.tiles.log_prob(index[:, :self.num_loops].long()).sum(-1)
        if self.learned:
            log_p = log_p + self._bits_log_prob(index[:, self.num_loops:])
        return log_p

    def entropy(self) -> torch.Tensor:
        entropy = self.tiles.entropy().sum(-1)
        if self.learned:
            entropy = entropy + self._bits_entropy()
        return entropy

    def sample(self) -> torch.Tensor:
        return torch.cat((self.tiles.sample(), self._sample_bits()), dim=1)

    def greedy(self) -> torch.Tensor:
        return torch.cat((self.tiles.probs.argmax(-1), self._greedy_bits()), dim=1)


def stats(distribution: TFSubsetDistribution, index: torch.Tensor, eps_distribution, eps) -> tuple[torch.Tensor, torch.Tensor]:
    """(log pi, entropy) of TF's parameters, with the same epsilon mixing as Tiling.distribution_stats."""
    log_p = distribution.log_prob(index)
    if eps is not None:
        eps_log_p = eps_distribution.log_prob(index)
        log_p = (log_p.exp() * (1 - eps) + eps_log_p.exp() * eps).log()
    return log_p, distribution.entropy()


def sample(distribution: TFSubsetDistribution, eps_distribution, uniform: bool, greedy: bool) -> torch.Tensor:
    if greedy:
        return distribution.greedy()
    if uniform:
        return eps_distribution.sample()
    return distribution.sample()


def slot_mask(state, k: int) -> torch.Tensor:
    """True for the slots that hold a candidate."""
    n = len(state.fusion_candidates.candidates) if state.fusion_candidates is not None else 0
    return torch.arange(k) < n


def bits_history(seq: list, truncate: int, k: int) -> torch.Tensor:
    """[truncate, K] fuse bits of each learned-subset TF in the op's sequence (zeros elsewhere)."""
    history = torch.zeros((truncate, k))
    for i, action in enumerate(seq):
        bits = getattr(action, 'subset_bits', None)
        if bits is not None and i < truncate:
            history[i, :len(bits)] = torch.tensor(bits[:k], dtype=history.dtype)
    return history.reshape(-1)
