#!/bin/bash
# Bundle everything that is NOT in git (data, baselines, training runs, evaluations, plots) into one zip,
# to copy to another machine. Code and docs are in git (branch fusion-v6); a copy of the docs goes in the zip too.
#
# Usage (login node, any folder):
#   bash scripts/fusion_data/pack_results.sh                 # -> /scratch/mh8826/fusion_export_<timestamp>/
#   bash scripts/fusion_data/pack_results.sh --list-only     # only write the file list + sizes, no zip
#   bash scripts/fusion_data/pack_results.sh [--list-only] OUT_DIR
# Options (env):
#   ALL_CHECKPOINTS=1  every checkpoint model_<N>.pt of every run (default: only the last one per run; +~25 GB)
#   FULL_MODELS=1      the exported eval full models /scratch/mh8826/data/full_models (+24 GB; default: not included)
#
# Default contents (paths inside the zip are relative to /scratch/mh8826):
#   MLIR-RL/data/fusion_blocks7, fusion_blocks7_trial_resnet18, fusion_units     blocks, units, manifests, splits
#   MLIR-RL/results/fusion_blocks7_results, fusion_units_results                 baseline times, train/val JSONs
#   fusion_runs/<run>/ (blocks7_A-D, fusion_*_agent): logs/ (exec_data.json = every measured schedule, train curves),
#                       tags, and the LAST models/model_<N>.pt
#   fusion_runs/eval_blocks7, eval_compare, plots, plots_blocks7, smoke_multi_tf, *_jobs.txt
#   checkpoints/v5_model_1200.pt                                                 the reference checkpoint
#   docs/                                                                         copies of the fusion docs
# Never included: running jobs' temp folders (.eval_tmp_*), symlinks, __pycache__.
set -eo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
ROOT=/scratch/mh8826
LIST_ONLY=0
[[ ${1:-} == --list-only ]] && { LIST_ONLY=1; shift; }
TS=$(date +%Y%m%d_%H%M)
OUT=${1:-$ROOT/fusion_export_$TS}
mkdir -p "$OUT/docs"
LIST=$OUT/filelist.txt

if squeue -u "$USER" -h -o %j 2>/dev/null | grep -q '^eval-b7'; then
    echo "NOTE: eval jobs (eval-b7-*) are still queued/running: their results in the zip will be partial."
fi

cd "$ROOT"
{
    find MLIR-RL/data/fusion_blocks7 MLIR-RL/data/fusion_blocks7_trial_resnet18 MLIR-RL/data/fusion_units \
         -type f ! -path '*/__pycache__/*' 2>/dev/null
    find MLIR-RL/results/fusion_blocks7_results MLIR-RL/results/fusion_units_results -type f 2>/dev/null
    for run in fusion_runs/blocks7_? fusion_runs/fusion_*_agent; do
        [[ -d $run ]] || continue
        find "$run" -type f ! -path "$run/models/*"
        if [[ ${ALL_CHECKPOINTS:-0} == 1 ]]; then
            find "$run/models" -type f -name 'model_*.pt' 2>/dev/null
        else
            ls "$run"/models/model_*.pt 2>/dev/null | sort -V | tail -1
        fi
    done
    find fusion_runs/eval_blocks7 fusion_runs/eval_compare fusion_runs/plots fusion_runs/plots_blocks7 \
         fusion_runs/smoke_multi_tf -type f 2>/dev/null
    ls fusion_runs/*_jobs.txt 2>/dev/null
    ls checkpoints/v5_model_1200.pt
    if [[ ${FULL_MODELS:-0} == 1 ]]; then find data/full_models -type f; fi
} | sort -u > "$LIST"

F=$REPO/rl_autoschedular/rl_autoschedular_v6/fusion
cp "$F/CHANGES.md" "$F/BLOCKS7_DATA.md" "$F/COST_MODEL_DATA.md" "$REPO/scripts/fusion_data/COMMANDS.md" "$OUT/docs/"
cp "$F/README.md" "$OUT/docs/fusion_layer_README.md"
cp "$REPO/scripts/fusion_data/README.md" "$OUT/docs/scripts_index_README.md"

BYTES=$(tr '\n' '\0' < "$LIST" | du -cb --files0-from=- | tail -1 | cut -f1)
{
    echo "fusion export $TS"
    echo "git: $(git -C "$REPO" rev-parse --abbrev-ref HEAD) $(git -C "$REPO" rev-parse --short HEAD)"
    echo "files: $(wc -l < "$LIST"), uncompressed: $(numfmt --to=iec "$BYTES")"
    echo "ALL_CHECKPOINTS=${ALL_CHECKPOINTS:-0} FULL_MODELS=${FULL_MODELS:-0}"
    echo; echo "size per top folder:"
    awk -F/ '{print $1"/"$2}' "$LIST" | sort | uniq -c | while read -r n d; do
        printf "  %-55s %6s files\n" "$d" "$n"
    done
    echo; echo "Paths are relative to /scratch/mh8826. Code: git branch fusion-v6. Docs: docs/ in this zip."
} > "$OUT/MANIFEST.txt"
cat "$OUT/MANIFEST.txt"

if [[ $LIST_ONLY == 1 ]]; then
    echo "list only: $LIST"; exit 0
fi
ZIP=$OUT/fusion_export_$TS.zip
# .pt checkpoints barely compress: store them; JSON/logs compress well (-6)
zip -q -6 -n .pt -@ "$ZIP" < "$LIST"
(cd "$OUT" && zip -q -r "$ZIP" MANIFEST.txt filelist.txt docs)
echo "zip: $ZIP ($(du -h "$ZIP" | cut -f1))"
echo "sha256: $(sha256sum "$ZIP" | cut -d' ' -f1)"
echo "Copy it to your machine (run there): scp $USER@<cluster login host>:$ZIP ."
