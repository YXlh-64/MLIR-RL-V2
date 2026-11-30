#!/bin/bash
# Progress of the blocks7 rows A, B, C, D (read-only). Run from the repo root:  bash scripts/fusion_data/status_blocks7.sh
cd "$(dirname "$0")/../.."
RUNS=/scratch/mh8826/fusion_runs
JOBS=$RUNS/blocks7_jobs.txt

echo "== jobs (latest submission of each step; ids from $JOBS)"
if [[ -f $JOBS ]]; then
    ids=$(grep -v -- '----' "$JOBS" | awk '{last[$3]=$4} END {for (s in last) print last[s]}' | paste -sd, -)
    [[ -n $ids ]] && sacct -j "$ids" -X -n --format=JobID%10,JobName%24,State%14,Elapsed,ExitCode | sort
else
    echo "no $JOBS yet (run scripts/fusion_data/run_blocks7.sh)"
fi
squeue -u "$USER" -h -o "%.10i %.24j %.8T %.10M %R" | grep -E "blocks7|fd-step|fd-base-blocks7" || true

count() {   # count FILE: ok / failed entries of a {name: ns} baseline JSON
    python3 -c "import json,sys; d=json.load(open(sys.argv[1])); ok=sum(v>0 for v in d.values()); print(f'{ok} ok, {len(d)-ok} failed, {len(d)} total', end='')" "$1" 2>/dev/null \
        && echo "  (last written $(date -r "$1" '+%F %T'))" || echo "not yet"
}
D=data/fusion_blocks7
B=results/fusion_blocks7_results/baselines/mlir
echo; echo "== data"
echo "models in manifest : $(python3 -c "import json; print(len(json.load(open('$D/blocks/blocks_manifest.json'))['models']))" 2>/dev/null || echo 'not yet')"
echo "blocks             : $(ls $D/blocks/*_block7_*.mlir 2>/dev/null | wc -l)"
echo "build errors       : $(python3 -c "import json; print([e['model'] for e in json.load(open('$D/build_errors.json'))])" 2>/dev/null || echo 'not yet')"
echo "baselines          : $(count $B/all_blocks.json)"
for f in $D/split.json $B/base_train.json $B/base_val.json; do
    [[ -f $f ]] && echo "ready              : $f"
done

echo; echo "== training (checkpoints every 50 iterations; 1,199 iterations, then model_1200.pt = finished)"
for row in A B C D; do
    dir=$RUNS/blocks7_$row
    n=$(ls "$dir"/models/model_*.pt 2>/dev/null | wc -l)
    last=$(ls "$dir"/models/model_*.pt 2>/dev/null | sed 's/.*model_//;s/\.pt//' | sort -n | tail -1)
    it=$(( $(cat "$dir/logs/train/final_speedup" 2>/dev/null | wc -l) / 64 ))
    printf "%-3s iterations=%-5s checkpoints=%-3s latest=%-6s %s\n" "$row" "$it" "$n" "${last:--}" "$([[ -d $dir ]] && echo "$dir" || echo 'not started')"
done
echo; echo "== training time (Slurm: start, elapsed / end of each training job)"
for row in A B C D; do
    id=$(awk -v n="train_blocks7_$row" '$3 == n {id=$4} END {print id}' "$JOBS" 2>/dev/null)
    [[ -n $id ]] && sacct -j "$id" -X -n --format=JobName%18,State%11,Start,End,Elapsed || echo "train-blocks7_$row: not submitted"
done
echo; echo "== tiled fusion outcomes (all iterations)"
python3 scripts/fusion_data/tf_stats.py $RUNS/blocks7_A $RUNS/blocks7_B $RUNS/blocks7_C $RUNS/blocks7_D
echo; echo "curves + training time: python3 scripts/fusion_data/plot_blocks7_all.py   -> $RUNS/plots_blocks7/blocks7_all_curves.png"
