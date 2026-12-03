"""Observation part of learned-subset TF (`fusion.learned_subset_tf` on): K candidate producer slots.

Replaces `ProducerOpFeatures` in `Observation.active_parts()` when the switch is on (off: never used).
One slot per candidate (`state.fusion_candidates`, operand order), each of size
    1 (valid) + len(EDGE_CLASSES) (edge-class one-hot) + LS (operand one-hot, index clamped to LS - 1)
      + OpFeatures.size() (the producer's features, exactly as ProducerOpFeatures encodes one producer).
Empty slots are all zeros (valid = 0) and are masked in the encoder and in the TF subset bits.
"""

import torch

from rl_autoschedular_v6.fusion import learned_subset
from rl_autoschedular_v6.observation import LS, ObservationPart, OpFeatures

N_CLASSES = len(learned_subset.EDGE_CLASSES)


def _k() -> int:
    return learned_subset.active().k


class CandidateProducers(ObservationPart):
    """K candidate producer slots: [valid | edge-class one-hot | operand one-hot | OpFeatures]."""

    @classmethod
    def slot_size(cls) -> int:
        return 1 + N_CLASSES + LS + OpFeatures.size()

    @classmethod
    def size(cls) -> int:
        return _k() * cls.slot_size()

    @classmethod
    def from_state(cls, state) -> torch.Tensor:
        slots = torch.zeros((_k(), cls.slot_size()))
        cset = state.fusion_candidates
        for i, cand in enumerate(cset.candidates[:_k()] if cset is not None else ()):
            slots[i, 0] = 1
            slots[i, 1 + learned_subset.class_index(cand.edge_class)] = 1
            slots[i, 1 + N_CLASSES + min(cand.operand, LS - 1)] = 1
            slots[i, 1 + N_CLASSES + LS:] = OpFeatures._from_features(cand.features)
        return slots.reshape(-1)

    @classmethod
    def split(cls, part: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """(valid [B, K] bool, edge-class id [B, K] long, operand id [B, K] long, features [B, K, F])."""
        slots = part.reshape(part.shape[0], _k(), cls.slot_size())
        valid = slots[:, :, 0] > 0.5
        class_id = slots[:, :, 1:1 + N_CLASSES].argmax(-1)
        operand_id = slots[:, :, 1 + N_CLASSES:1 + N_CLASSES + LS].argmax(-1)
        return valid, class_id, operand_id, slots[:, :, 1 + N_CLASSES + LS:]
