# V6: current operation features and autoregressive tile sizes

V6 extends the standalone V5 policy with two changes. Its execution backend
also uses fresh interpreters to avoid fork/pipe races in parallel training:

1. `OpFeatures.from_state` encodes `state.operation_features`, so the transformer
   sees the bounds and access ordering maintained by environment transformations.
   `original_operation_features` remains a provenance snapshot. Observation sizes
   and offsets are unchanged. This uses the environment's existing symbolic
   feature updates; it does not reparse transformed MLIR after every decision.
2. Tiling, tiled parallelization and tiled fusion each have a separate recurrent
   tile head. Given the policy state embedding, it samples loop dimensions in
   order: `p(t | s) = product_i p(t_i | s, t_<i)`.

## Decoder and PPO contract

`actions/tiling.py` contains the tiling action, `TilingHead` GRU decoder and
`TilingDistribution`, initialized from the policy embedding. Every step consumes
the previous tile token (or a start token)
and the loop-depth embedding before producing the next masked categorical.
Teacher forcing consumes recorded tokens in the same order when PPO evaluates
likelihoods. A dimension's own token is never used to predict that dimension.

The action representation is unchanged: `max_num_loops` integer tokens for each
T/TP/TPF parameter segment. Token 0 means no tiling; token j > 0 means tile size
`2**(j-1)`. Existing factor/bound masks apply at every step. Padding is forced to
zero and contributes zero log probability and zero entropy.

Joint log probability is the sum of conditional log probabilities. The entropy
regularizer sums conditional entropies along recorded prefixes; it is a
sampled-prefix estimate, not exhaustive enumeration of joint entropy. Greedy
evaluation chooses the best next conditional token at each dimension; it does
not claim to solve global joint MAP decoding.

Policy encoder dropout is disabled during sampling and likelihood evaluation,
including attention dropout. Gradients remain enabled during updates, and the
caller's module modes are restored. The value encoder retains its configured
training behavior. Epsilon exploration, when enabled, mixes complete policy and
uniform action probabilities, matching the single branch selected by sampling.
Uniform exploration uses the same sequential decoder with zero conditional
logits over legal choices. Flat independent-policy logits are rejected. The
initial profile uses entropy exploration.

Cache-aware constraints are not included. Legality is still defined by existing
per-dimension masks; the learned conditional distribution can account for
interactions without claiming a hardware cache budget.

## Configuration and checkpoints

`tile_decoder_hidden_size` defaults to 128; `tile_token_embedding_size` defaults
to 32. Both must be positive integers. The dedicated profile is
`config/v6/v6_current_autoregressive.json`, with outputs under
`results/single_operations_v6_isolated`.

The new recurrent head parameters make independent-head V5/initial-V6 checkpoints
incompatible. Strict loading deliberately rejects them. Start a fresh run rather
than resuming those weights or optimizer states. Preserve the old output folders.
Consolidating the decoder into `tiling.py` preserves existing autoregressive
checkpoint parameter names and strict loading.
Use the archived V5 package with its matching configuration for the control.
Fresh interpreters replace forked managers; the incompatible CLI fallback is
removed. Complete training benchmark jobs have a deadline and retained diagnostic
artifacts. This repair leaves model parameter names and optimizer shapes unchanged.

The runtime baseline protocol is unchanged, but baseline source fingerprints must
match the updated V6 package, so generate baselines for the new profile.

```bash
python scripts/data/prepare_single_operations.py \
  --template config/v6/v6_current_autoregressive.json \
  --output results/single_operations_v6_isolated
bash scripts/train/train.sh results/single_operations_v6_isolated/config.json --dry-run
```

Preparation and dry-run do not train. See
[the single-operation workflow](../../docs/pipeline/SINGLE_OPERATIONS.md) for the
separate baseline, training and evaluation commands and measurement limitations.

## Focused verification

From the repository root, source `scripts/utils/environment.sh` with
`PROJECT_ROOT="$PWD"`, then set `CONFIG_FILE_PATH=config/v6/v6_current_autoregressive.json`
before agent imports. Run:

```bash
python -m unittest discover -s tests -p 'test_v6_*.py' -v
```

Tests cover transformed-feature encoding, autoregressive causality and normalized
probabilities, tile masks/padding, PPO likelihood replay, epsilon probabilities,
a tiny synthetic-reward rollout/PPO update, and strict checkpoint round trips.
The tiny update checks optimization mechanics, not measured policy improvement.
