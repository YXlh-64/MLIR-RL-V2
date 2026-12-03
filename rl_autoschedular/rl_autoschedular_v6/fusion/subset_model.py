"""Network of learned-subset TF (`fusion.learned_subset_tf` on): K-candidate encoder + pointer-style subset head.

Used only through the guarded hooks of `model.py` (off: never imported, so the network is unchanged).

Encoder (`SubsetTransformerEmbedding`, same Transformer as `TransformerEmbedding`; it only builds a different
token sequence):
    [CLS] [consumer summary] [K candidate summaries] [L consumer loop tokens] [K x L candidate loop tokens]
- every candidate token has the existing "producer" role embedding (role 2), the usual token-type and loop-
  depth embeddings, plus an edge-class embedding and an operand-index embedding of its candidate;
- no slot-index embedding: the candidates form a set (the Transformer has no positional encoding);
- empty slots (and their loop tokens) are padding (src_key_padding_mask).
Output: the same pooled vector + action history as TransformerEmbedding (so the backbone and the value net
are unchanged), and, for the subset head, the encoded candidate summaries h_i and the encoded CLS token.

Subset head (`SubsetHead`): logit_i = MLP([h_i ; h_CLS]), one Bernoulli logit per slot. Factorized: it sees
the state only, not the sampled tiles. An autoregressive version (bits conditioned on the tiles, or tiles on
the bits) would pass that information as `context` and concatenate it in `SubsetHead.forward`.
In `random` mode the policy gets zero logits (p = 0.5) and there is no head.
"""

import torch
import torch.nn as nn

from rl_autoschedular_v6.fusion import learned_subset
from rl_autoschedular_v6.fusion.subset_observation import CandidateProducers
from rl_autoschedular_v6.model import TransformerEmbedding
from rl_autoschedular_v6.observation import LS, ActionHistory, NumLoops, Observation, OpFeatures


class SubsetTransformerEmbedding(TransformerEmbedding):
    """TransformerEmbedding over the consumer and its K candidate producers."""

    is_subset_embedding = True

    def __init__(self):
        super().__init__()
        self.k = learned_subset.active().k
        self.edge_class_embedding = nn.Embedding(len(learned_subset.EDGE_CLASSES), self.d_model)
        self.operand_embedding = nn.Embedding(LS, self.d_model)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.encode(obs)[0]

    def encode(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(pooled + action history [B, out], candidate summaries [B, K, d], CLS [B, d])."""
        batch_size, k, n_loops, d = obs.shape[0], self.k, self.max_num_loops, self.d_model
        device = obs.device
        loop_tokens = self._TransformerEmbedding__loop_tokens            # name-mangled helpers of the parent
        add_structure = self._TransformerEmbedding__add_structure_embeddings

        consumer_feats = Observation.get_part(obs, OpFeatures)
        slot_valid, class_id, operand_id, cand_feats = CandidateProducers.split(
            Observation.get_part(obs, CandidateProducers))
        action_history = Observation.get_part(obs, ActionHistory)
        consumer_num_loops = Observation.get_part(obs, NumLoops).to(dtype=torch.long)

        flat = cand_feats.reshape(batch_size * k, -1)
        consumer_loop, _ = loop_tokens(consumer_feats)
        cand_loop, cand_loop_valid = loop_tokens(flat)
        cand_loop = cand_loop.reshape(batch_size, k * n_loops, d)
        cand_loop_valid = (cand_loop_valid.reshape(batch_size, k, n_loops) & slot_valid.unsqueeze(-1)).reshape(batch_size, -1)

        consumer_summary = self.summary_proj(consumer_feats).unsqueeze(1)
        cand_extra = self.edge_class_embedding(class_id) + self.operand_embedding(operand_id)     # [B, K, d]
        cand_summary = self.summary_proj(flat).reshape(batch_size, k, d) + cand_extra
        cand_loop = cand_loop + cand_extra.repeat_interleave(n_loops, dim=1)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)

        loop_depths = torch.arange(1, n_loops + 1, device=device).unsqueeze(0).expand(batch_size, -1)
        consumer_loop_valid = loop_depths <= consumer_num_loops.unsqueeze(1)

        def full(n, value, dtype=torch.long):
            return torch.full((batch_size, n), value, dtype=dtype, device=device)

        tokens = torch.cat((cls_tokens, consumer_summary, cand_summary, consumer_loop, cand_loop), dim=1)
        role_ids = torch.cat((full(1, 0), full(1, 1), full(k, 2), full(n_loops, 1), full(k * n_loops, 2)), dim=1)
        type_ids = torch.cat((full(1, 0), full(1, 1), full(k, 1), full(n_loops, 2), full(k * n_loops, 2)), dim=1)
        depth_ids = torch.cat((full(1, 0), full(1, 0), full(k, 0), loop_depths, loop_depths.repeat(1, k)), dim=1)
        valid_mask = torch.cat((full(1, True, torch.bool), full(1, True, torch.bool), slot_valid,
                                consumer_loop_valid, cand_loop_valid), dim=1)

        tokens = add_structure(tokens, role_ids, type_ids, depth_ids)
        encoded = self.out_norm(self.transformer(tokens, src_key_padding_mask=~valid_mask))

        if self.pooling == 'mean':
            weights = valid_mask.unsqueeze(-1).to(encoded.dtype)
            pooled = (encoded * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        else:
            pooled = encoded[:, 0, :]
        return torch.cat((pooled, action_history), dim=1), encoded[:, 2:2 + k, :], encoded[:, 0, :]


class SubsetHead(nn.Module):
    """Pointer-style head: one fuse logit per candidate slot, logit_i = MLP([h_i ; h_CLS])."""

    def __init__(self, d_model: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))

    def forward(self, cand_h: torch.Tensor, cls_h: torch.Tensor, context: torch.Tensor = None) -> torch.Tensor:
        # `context` is reserved for an autoregressive version (e.g. an embedding of the sampled tiles).
        x = torch.cat((cand_h, cls_h.unsqueeze(1).expand_as(cand_h)), dim=-1)
        return self.mlp(x).squeeze(-1)


def policy_logits(policy, obs: torch.Tensor) -> list:
    """PolicyModel.forward's logits list (selection + per action), with TF's K subset logits appended."""
    from rl_autoschedular_v6.actions import ActionSpace, TiledFusion

    embedded, cand_h, cls_h = policy.embedding.encode(obs)
    embedded = policy.backbone(embedded)
    logits = [head(embedded) if head else None for head in policy.heads]
    if learned_subset.active().learned:
        bits = policy.subset_head(cand_h, cls_h)
    else:
        bits = torch.zeros(cand_h.shape[:2], dtype=cand_h.dtype, device=cand_h.device)   # random: p = 0.5
    tf = 1 + ActionSpace.action_number(TiledFusion)       # logits[0] = action selection
    logits[tf] = torch.cat((logits[tf], bits), dim=1)
    return logits
