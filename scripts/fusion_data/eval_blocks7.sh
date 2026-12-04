#!/bin/bash
# Full-model evaluation of the blocks7 agents, each in TWO versions (submitted at once, one job per agent x version):
#   raw       the full models as they are               (config/fusion/blocks7_<row>_eval_raw.json, prefuse off)
#   prefused  the full models after the green pre-fusion (config/fusion/blocks7_<row>_eval_prefused.json, prefuse on)
# Speedup is ALWAYS against the raw baseline (no fusion): eval_fullmodel_no_llama.json, the same 12 models as before.
# Every evaluated program is also checked against the raw model's outputs (OUTPUT_CHECK=1, fusion/output_check.py).
# Checkpoint: the final one, models/model_1200.pt (override with STEP=<N>).
# If model_1200.pt is not there yet but the row's training job (blocks7_jobs.txt) is still queued/running, the row's
# evals are submitted with --dependency=afterok:<training job> (added 2026-12-05).
#
# Run from the repo root on a login node:
#   bash scripts/fusion_data/eval_blocks7.sh            # rows A B C
#   bash scripts/fusion_data/eval_blocks7.sh D          # later, when D has finished
#   EVAL_OUT=/scratch/mh8826/fusion_runs/eval_blocks7/<timestamp> bash scripts/fusion_data/eval_blocks7.sh D
#   EVAL_OUT=... bash scripts/fusion_data/eval_blocks7.sh v5   # the reference checkpoint v5_model_1200 (not trained
#        here): /scratch/mh8826/fusion_runs/v5_model_1200/models, configs config/fusion/v5_1200_eval_{raw,prefused}.json
#        add the rows to an EXISTING eval folder (its agents.tsv is extended, nothing there is overwritten),
#        so one comparison / plot covers all agents
# Size per job (env): EVAL_CPUS (default 64), EVAL_MEM (default 256G), EVAL_TIME (default 2-00:00:00).
# Each model runs with 8 OpenMP threads (as the baselines were timed); EVAL_CPUS/8 models run at once.
# Output: /scratch/mh8826/fusion_runs/eval_blocks7/<timestamp>/
#   <row>_<version>.json (exec times), <row>_<version>_output_check/<model>.json, <row>_<version>_logs/,
#   comparison.md / .csv / .png (written by a summary job after all evals finish)
set -eo pipefail
cd "$(dirname "$0")/../.."
RUNS=/scratch/mh8826/fusion_runs
STEP=${STEP:-1200}
if [[ $# -eq 0 ]]; then ROWS=(A B C); else ROWS=("$@"); fi
ckpt_dir() { if [[ $1 == v5 ]]; then echo "$RUNS/v5_model_1200/models"; else echo "$RUNS/blocks7_$1/models"; fi; }
config_of() { if [[ $1 == v5 ]]; then echo "config/fusion/v5_1200_eval_$2.json"; else echo "config/fusion/blocks7_${1}_eval_$2.json"; fi; }
declare -A WAIT   # row -> training job id, when the checkpoint is not there yet but the training is still running
for row in "${ROWS[@]}"; do
    if [[ ! -f $(ckpt_dir "$row")/model_$STEP.pt ]]; then
        tj=$(awk -v n="train_blocks7_$row" '$3 == n {id=$4} END {print id}' "$RUNS/blocks7_jobs.txt" 2>/dev/null)
        if [[ $row != v5 && $STEP == 1200 && -n $tj && -n $(squeue -h -j "$tj" 2>/dev/null) ]]; then
            WAIT[$row]=$tj; echo "$row: model_1200.pt not there yet; its evals wait for training job $tj (afterok)"
        else
            echo "missing $(ckpt_dir "$row")/model_$STEP.pt"; exit 1
        fi
    fi
    for v in raw prefused; do
        [[ -f $(config_of "$row" "$v") ]] || { echo "missing $(config_of "$row" "$v")"; exit 1; }
    done
done
if [[ -n ${EVAL_OUT:-} ]]; then
    OUT=$EVAL_OUT
    [[ -f $OUT/agents.tsv ]] || { echo "EVAL_OUT=$OUT has no agents.tsv"; exit 1; }
    for row in "${ROWS[@]}"; do
        ! grep -q "^${row}_" "$OUT/agents.tsv" || { echo "row $row is already in $OUT/agents.tsv"; exit 1; }
    done
else
    OUT=$RUNS/eval_blocks7/$(date +%Y%m%d_%H%M)
fi
mkdir -p "$OUT" logs
EVAL_CPUS=${EVAL_CPUS:-64}; EVAL_MEM=${EVAL_MEM:-256G}; EVAL_TIME=${EVAL_TIME:-2-00:00:00}
(( EVAL_CPUS % 8 == 0 )) || { echo "EVAL_CPUS must be a multiple of 8"; exit 1; }
PARALLEL=$(( EVAL_CPUS / 8 ))
export FUSION_OMP_THREADS=8 FUSION_EXEC_WORKERS=$PARALLEL

[[ -n ${EVAL_OUT:-} ]] || : > "$OUT/agents.tsv"   # label config checkpoint_dir step result_json (plot_eval_compare.py)
ids=()
for row in "${ROWS[@]}"; do
    for v in raw prefused; do
        label=${row}_$v
        cfg=$(config_of "$row" "$v")
        echo -e "$label\t$cfg\t$(ckpt_dir "$row")\t$STEP\t$OUT/$label.json" >> "$OUT/agents.tsv"
        dep_train=(); [[ -n ${WAIT[$row]:-} ]] && dep_train=(--dependency="afterok:${WAIT[$row]}")
        id=$(bash scripts/fusion_data/submit.sh --parsable "${dep_train[@]}" --cpus-per-task="$EVAL_CPUS" --mem="$EVAL_MEM" \
             --time="$EVAL_TIME" --job-name="eval-b7-$label" \
             scripts/fusion_data/sbatch/eval_fullmodel.sbatch "$cfg" "$(ckpt_dir "$row")" "$STEP" \
             "$OUT/$label.json" "$PARALLEL" 1)
        echo "eval $label (model_$STEP) -> $id"; ids+=("$id")
        echo "$(date '+%F %T') eval_$label $id" >> "$RUNS/blocks7_jobs.txt"
    done
done
if [[ -n ${EVAL_OUT:-} ]]; then   # the summary also waits for evals of this folder that are still queued / running
    for label in $(cut -f1 "$OUT/agents.tsv"); do
        old=$(awk -v n="eval_$label" '$3 == n {id=$4} END {print id}' "$RUNS/blocks7_jobs.txt")
        [[ -n $old && -n $(squeue -h -j "$old" 2>/dev/null) ]] && ids+=("$old")
    done
fi
dep=$(IFS=:; echo "${ids[*]}")
id=$(sbatch --parsable --dependency="afterany:$dep" --job-name=eval-b7-summary scripts/fusion_data/sbatch/step.sbatch \
     python scripts/fusion_data/plot_eval_compare.py "$OUT")
echo "summary (after all evals) -> $id"
echo "$(date '+%F %T') eval_blocks7_summary $id" >> "$RUNS/blocks7_jobs.txt"
echo "Results will be in $OUT  (comparison.md, comparison.csv, comparison.png)"
