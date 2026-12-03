# Learned producer subset for Tiled Fusion (`fusion.learned_subset_tf`)

Status (2026-12-03): implemented and tests written; **nothing run yet** (commands: `scripts/fusion_data/COMMANDS.md` §13–14).
Choices marked **PROVISIONAL (decision N)** are config parameters with a default; the open decisions are listed at the end.

## 1. Goal
Today TF fuses producers chosen by a rule (`producers[-1]`, M4's choice, or all producers with `multi_producer_tf`).
With this switch the agent **sees** up to K candidate producers per consumer and **chooses** which of them TF fuses:
TF parameters = the existing tile sizes + one fuse bit per candidate slot.
A `random` mode (bits drawn with p = 0.5, not learned) is the control: does learning the subset help, or only fusing more?

## 2. Switch and parameters (`fusion` section)
```jsonc
"learned_subset_tf": "off",          // "off" (default) | "learned" (row E) | "random" (row E_rand)
"learned_subset_params": {
  "max_candidates": 4,               // K slots                                  PROVISIONAL (decision 1)
  "include_init_candidates": true,   // offer init/fill producers                PROVISIONAL (decision 2)
  "linked_rule": "greedy_operand",   // or "drop_linked"                         PROVISIONAL (decision 9)
  "empty_subset": "tp",              // or "forbid"                              PROVISIONAL (decision 3)
  "on_transform_failure": "penalty"  // only value implemented                   PROVISIONAL (decision 4)
}
```
Validation (`FusionConfig.__post_init__` → `learned_subset.validate`): unknown keys and invalid values are rejected
(also with the switch off); `multi_producer_tf`, `producer_select` and `tile_guard` are rejected when the switch is on
(PROVISIONAL, decision 5). `learned_subset_tf` is not in `MODULE_FLAGS` (it does nothing at load time).

Every hook reads the switch through **one** function, `learned_subset.active()` (None when off). Tests patch
`learned_subset.load_fusion_config` once to turn it on everywhere.

## 3. Candidate list (`learned_subset.build_candidates`, computed in `Env.__init_op_state`)
1. distinct Linalg producers of the consumer; operand = smallest operand index that reads it; **sorted by operand index**;
2. `multi_use` excluded (result has another user, from `multi_tf.users_by_tag`): hard constraint (wrong outputs otherwise, smoke check 2026-11-30);
3. init producers excluded unless `include_init_candidates`;
4. linked pairs (one feeds the other, `multi_tf._linked`'s rule): `greedy_operand` keeps the earlier in operand order,
   `drop_linked` drops both. Needed because fusing both members would rewrite the use inside the other's fused clone,
   which the feature update cannot express (same reason as in `multi_tf`), and the factorized bits cannot express "not both";
5. the first K are kept (`over_k` logged).

Each candidate carries tag, operand index, edge class (`producer_select.edge_class` → short name), position in the
benchmark's op order (fusion order) and a copy of its features. Stored in the new `OperationState.fusion_candidates`
(default None; `copy()` shares it, it is immutable).
`state.producer_tag / producer_operand_idx / producer_features` = the first candidate (or None): TF is allowed iff there is ≥ 1 candidate.

### Readers of `producer_tag` / `producer_features` / `producer_operand_idx` (decision 6)
| reader | learned / random mode |
|---|---|
| `env.__init_op_state` | sets them to the first candidate |
| `observation.ProducerOpFeatures` | not used: replaced by `CandidateProducers` |
| `TiledFusion.is_allowed` | `producer_tag is not None` ⇔ ≥ 1 candidate |
| `TiledFusion.action_mask` (tile guard) | not reached: `tile_guard` rejected (decision 5) |
| `TiledFusion.__init__` | stores the first candidate; with subset bits, `multi_producers` = the chosen subset and is what `__str__`, `_apply_ready`, `update_features` use |
| `TiledFusion.update_producer_features` | multi path: `state.producer_features` for the first candidate (same features as `bench.operations[tag]`), `bench.operations[tag]` for the others |
| `TiledFusion.from_str` | learned branch: tags → bits from the candidate list; `producer_tag` not used |
| `multi_tf.select / resolve` | not reached: `multi_producer_tf` rejected |

## 4. Files
New (all under `fusion/`): `learned_subset.py` (settings, validation, candidates, choice stats, log summary),
`subset_observation.py` (`CandidateProducers`), `subset_action.py` (`TFSubsetDistribution`, masks, history),
`subset_model.py` (`SubsetTransformerEmbedding`, `SubsetHead`, `policy_logits`), `tests/test_learned_subset.py`,
this note. Configs `config/fusion/blocks7_E{,_rand}{,_eval_raw,_eval_prefused}.json`.
Script `scripts/fusion_data/candidate_stats.py` (Phase 0).

Hooks in existing v6 files (each behind `learned_subset.active()`; off = the previous code path):
| file | hook |
|---|---|
| `fusion/config.py` | 2 fields + `__post_init__` validation |
| `state.py` | `OperationState.fusion_candidates = None` (+ copied in `copy`) |
| `env.py` | `__init_op_state`: candidate list, first candidate as `producer_tag` |
| `observation.py` | `Observation.active_parts()` (= `parts` when off) used by `cumulative_sizes`, `part_number`, `from_state` |
| `actions/__init__.py` | `action_by_index`: TF index split into tiles + bits |
| `actions/tiled_fusion.py` | `subset_bits` kw (`__new__`/`__init__`), `set_subset`, `from_str` branch, `params_size`, `mask_size`, `history_size`, `action_mask`, `action_history`, `distribution`, `distribution_stats`, `sample` (each calls `super()` when off) |
| `model.py` | `_make_embedding()` for policy + value; `subset_head` created last and only in learned mode; `PolicyModel.forward` branch |
| `ppo.py` | `subset_*` keys appended to the `tf_actions` log line |
Not changed: `rl_autoschedular_v5`, `transforms.py` (`transform_TF_multi` reused), `multi_tf.py`, benchmarks, data, baselines, existing configs.

## 5. Observation, network and shapes
Notation: L = `max_num_loops`, LS = `max_num_stores_loads`, LSD = `max_num_load_store_dim`, T = `num_tile_sizes`,
F = `OpFeatures.size()` = |OperationType| + 2L + 2·LS·LSD·L + 5, C = 9 edge classes, d = `transformer_d_model`,
H = action-history size, M = action-mask size, K = `max_candidates`.

| | off (unchanged) | on |
|---|---|---|
| observation | F (consumer) + F (producer) + H + 1 + M | F + K·(1 + C + LS + F) + (H + truncate·K) + 1 + (M + K) |
| TF index (params) | L | L + K |
| TF mask / logits | L·(T+1) | L·(T+1) + K (K logits from the subset head) |
| TF history | truncate·L·(T+1) | + truncate·K (bits of each TF in the sequence) |
| Transformer tokens | 3 + 2L (27 at L = 12) | 2 + K + L + K·L (66 at L = 12, K = 4) |
| extra parameters | 0 | 2·(C + LS)·d (edge-class + operand embeddings, policy and value encoders) + 2·512·truncate·K (first layer of policy backbone and value net, longer history) + (2d² + 2d + 1) (head) = 31,489 at d = 64, LS = 12, truncate = 5, K = 4 |

Candidate slot = [valid | edge-class one-hot | operand one-hot (index clamped to LS − 1) | producer OpFeatures]; empty slots are zeros.
Encoder: `[CLS] [consumer summary] [K candidate summaries] [L consumer loops] [K·L candidate loops]`; candidate tokens use
the existing producer role embedding + edge-class + operand embeddings; **no slot-index embedding** (the encoder has no
positional encoding, so the candidates are a set); empty slots and their loops are padding. The pooled output (+ history)
feeds the unchanged backbone / value net.
Subset head (learned): logit_i = MLP([h_i ; h_CLS]) on the encoded candidate summary and CLS tokens. In random mode:
zero logits, no head.
Shape budget (decision 7): 27 → 66 tokens at d = 64 and 2 layers; the observation grows by about (K − 1)·F floats per
state (≈ 10.5k floats at K = 4, L = LS = LSD = 12; F ≈ 3.5k). No reduction proposed (e.g. loop tokens for the top candidates only) unless
training time shows it matters; the training-time plots of the blocks7 rows will show it.

## 6. log π, entropy, masks, sampling
`TFSubsetDistribution` (duck-typed like a torch distribution for `ActionSpace`):
- bits of slots without a candidate arrive as −inf logits (mask) → probability 0, excluded from every sum;
- **log π(TF params) = Σ_loops log Categorical(tile) + Σ_valid log Bernoulli(bit)**; entropy summed the same way;
  `ActionSpace.distributions_stats` adds it to the selection log-prob only for rows that selected TF (unchanged code);
- tiles and bits are **factorized** (both see the state only). An autoregressive version changes `SubsetHead.forward`
  (its `context` argument) and `TFSubsetDistribution.sample` / `log_prob` only;
- epsilon mixing (unused: `init_epsilon` 0) is applied to the joint probability, as `Tiling` does;
- greedy (evaluation): tile argmax, bit = logit > 0;
- random mode: bits ~ Bernoulli(0.5) on valid slots, also in greedy evaluation; their terms are **left out** of log π and entropy (constants);
- `empty_subset = forbid`: bits conditioned on ≥ 1 valid bit (log π_bits −= log(1 − Π(1 − p_i)); empty draws redrawn up to 64 times, then the most likely bit is set; entropy stays the unconditioned one).

The sampled TF index is `[tiles (L) | bits (K)]`; `action_by_index` builds `TiledFusion(tiles, state, subset_bits=bits)`:
- all parallel tile sizes 0 → TP (unchanged rule; bits ignored but still part of log π, which stays the probability of the sampled index);
- empty subset (`empty_subset = tp`) → **TP of the consumer** (same object/string as TP, marked `from_empty_subset` for the log);
- otherwise `multi_producers` = the chosen candidates, nearest the consumer first; string `TPF(t1+t2;tiles)` (one tag: `TPF(t1;tiles)`); applied with `transform_TF_multi` (one producer: the `transform_TF` script).

## 7. Transform failure (decision 4)
`penalty` (provisional): the chosen subset is applied **exactly**; if the transform fails when the sequence is applied,
the reward is −5 as for any failed transform. There is no dry run and no fallback, so the applied subset is always the
sampled one and log π matches the action. A feature-update error at step time ends the op (unchanged `Env.step`).

## 8. Interaction with other switches (decision 5)
| switch | with learned / random subset |
|---|---|
| `prefuse` | allowed (rows E, E_rand: on, as C) |
| `multi_producer_tf` | rejected (TF's producers come from the bits) |
| `producer_select` | rejected (no primary producer) |
| `tile_guard` | rejected (reads one producer; applying it to the union of all candidates would mask tiles for producers the agent may not fuse) |
| `sampling_weights` | allowed (independent) |

## 9. Logging (`logs/train/tf_actions`, one line per iteration)
Unchanged keys (multi_tf summary; outcome labels `learned` / `random` / `failed:<mode>`), plus with the switch on:
`subset_tf_actions`, `subset_outcomes` (ok / failed / not_applied / timeout), `subset_empty_as_tp`, `subset_size_per_tf`,
`subset_fused_by_class`, `subset_skipped_by_class` (offered, not chosen), `subset_excluded_{multi_use,init,linked,over_k}_by_class`,
`subset_tf_with_class` and `subset_failure_rate_by_class` (TF actions that fused ≥ 1 producer of the class, share that failed).

## 10. Tests (`fusion/tests/`, written, not run)
- `test_regression_v5.py` (appended, existing tests unchanged): switch off = v5 for the network (state dict, parameter
  count, no head), every observation, seeded samples (index, log π, entropy) and action strings along full rollouts of the fixtures.
- `test_learned_subset.py`: config validation; candidate order / multi_use / init / linked rules / K cap (synthetic and
  diamond_ew, matmul_fill_bias, residual_stack); observation slots, padding and the TF slot mask; shape and parameter-count
  formulas; log π = tiles + valid Bernoullis (learned) or tiles only (random), invalid slots never fused, random bits
  ignore the network; `forbid` normalization; applied IR fuses exactly the chosen producers (clones inside the forall,
  no clone of a skipped one) and the output is allclose (`check.py`); `from_str(str(action))` round trip; TF history bits;
  empty subset = TP; index split in `action_by_index`; log summary; row E configs (= C except flags, tags, results_dir).

## 11. Decisions
| # | decision | provisional | where to change |
|---|---|---|---|
| 1 | K | 4 | `max_candidates` in the six E configs (default in `SubsetParams`) |
| 2 | init / fill producers as candidates | offered (class visible) | `include_init_candidates` |
| 3 | empty subset | TP of the consumer | `empty_subset` (`forbid` implemented) |
| 4 | transform failure | penalty −5, no fallback | `on_transform_failure` (only `penalty` implemented) |
| 5 | other switches | `multi_producer_tf`, `producer_select`, `tile_guard` rejected | `learned_subset.validate` |
| 6 | readers of `producer_tag` | table in §3 | `env.py` hook |
| 7 | shape budget | no reduction | — |
| 9 | linked pairs in learned mode | greedy in operand order | `linked_rule` (`drop_linked` implemented) |
| 10 | random mode in evaluation | bits stay random (p = 0.5) | `TFSubsetDistribution._greedy_bits` |
