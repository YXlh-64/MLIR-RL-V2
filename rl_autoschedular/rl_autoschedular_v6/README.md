# V6: current operation features with V5 tiling

V6 retains one policy contribution: `OpFeatures.from_state` encodes
`state.operation_features`. The transformer therefore sees the loop bounds and
access ordering maintained by environment transformations.
`original_operation_features` remains a provenance snapshot. Observation sizes
and offsets are unchanged. These are symbolic feature updates; transformed MLIR
is not reparsed after every decision.

## Tiling and PPO contract

Tiling uses the original V5 independent categorical policy:
`p(t | s) = product_i p(t_i | s)`. Tiling, tiled parallelization and tiled fusion
have separate dense heads. There is no recurrent tile decoder or conditioning on
previous tile choices. Interchange retains its existing pointer mechanism.

Each action stores `max_num_loops` integer tokens. Token 0 means no tiling;
token j > 0 means tile size `2**(j-1)`. Per-dimension factor/bound masks retain
only legal choices, and padded dimensions permit only token zero. Joint log
probabilities and entropies sum the independent dimension contributions. Greedy
evaluation takes each dimension's maximum-probability tile.

Policy encoder dropout remains disabled during sampling and likelihood
evaluation, including attention dropout. Gradients remain enabled during updates
and the caller's module modes are restored. The value encoder retains its
configured training behavior. Epsilon exploration mixes complete policy and
uniform action probabilities, matching the branch selected during sampling.

## Configuration and checkpoint compatibility

Use `config/v6/v6_current_features.json`. Its outputs are isolated under
`results/single_operations_v6_current_features`. The `v6_single_operations.json`
profile also selects current features and independent tiling. Obsolete tile
decoder configuration fields have been removed. Both profiles now target 1,000
iterations; preparation defaults to the same budget. Each iteration collects
64 benchmark episodes and performs four PPO epochs on the resulting transitions.
The final checkpoint is `model_1000.pt`, with intermediate checkpoints every 50
iterations. `config/v6/checkpoints_v5_1200_v6_current_features_1000.json` selects
the new final checkpoint for comparison against V5 `model_1200.pt`.

Commit `1288d1e` preserves the previous implementation with both current features
and autoregressive tiling. The existing autoregressive `model_500.pt`, its
training configurations, baselines and comparison results remain in their
original output directories. Loading or evaluating that checkpoint requires the
implementation from that commit. Strict loading rejects autoregressive weights
in the current dense-head architecture; no optimizer or weight migration is
performed. The historical V5/V6 comparison manifest targets that old checkpoint.

Dense head parameter names and shapes match V5 when every architecture setting
matches. This does not make arbitrary V5 configurations interchangeable. Use a
fresh run and fresh matching baseline metadata for this feature-only experiment.
The execution backend retains fresh benchmark interpreters, bounded worker
lifetimes, and diagnostic artifacts from the earlier execution repairs.

```bash
python scripts/data/prepare_single_operations.py \
  --template config/v6/v6_current_features.json \
  --output results/single_operations_v6_current_features --iterations 1000
bash scripts/train/train.sh results/single_operations_v6_current_features/config.json --dry-run
```

Preparation and dry-run do not train. See
[the single-operation workflow](../../docs/pipeline/SINGLE_OPERATIONS.md) for the
separate baseline, training and evaluation stages and measurement limitations.

## Focused verification

From the repository root, source `scripts/utils/environment.sh` with
`PROJECT_ROOT="$PWD"`, then set
`CONFIG_FILE_PATH=config/v6/v6_current_features.json` before agent imports:

```bash
python -m unittest discover -s tests -p 'test_v6_*.py' -v
```

Tests cover current transformed-feature encoding, independent tile probabilities,
legality/padding, PPO likelihood replay, epsilon exploration, a tiny synthetic
rollout/PPO update and strict checkpoint round trips. The tiny update checks
optimization mechanics rather than measured policy improvement.
