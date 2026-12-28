#!/usr/bin/env bash
# Run from the checkout. All submissions are intercepted, even on Slurm.
set -euo pipefail
export WORK=$(mktemp -d)
root="$WORK/runs/flux_default"
cache="$root/eval_full/cfg3.5_steps50_res1024"
adapter="$root/train/flowratio/v033"
export TUNE_TRAIN=0 GPU_TYPE=h100 TUNE_PARALLEL=8
unset CPU_PARTITION
sbatch() {
    echo "$*" >> "$WORK/calls"
    echo "$BASHPID"
}
export -f sbatch
fixture() {
    mkdir -p "$(dirname "$1")"
    echo fixture > "$1"
}
fixture "$WORK/.ready"
fixture "$root/plan.json"
fixture "$root/train/flowratio/completed.json"
for step in 1840 3680; do
    fixture "$adapter/checkpoint-$step/pytorch_lora_weights.safetensors"
done
if [[ $OSTYPE == msys* ]]; then
    (cd "$adapter" && powershell.exe -NoProfile -Command 'New-Item -ItemType Junction -Path final -Target checkpoint-3680' >/dev/null)
else
    ln -s checkpoint-3680 "$adapter/final"
fi
bash submit_tune.sh --dev-only
[[ $(wc -l < "$WORK/calls") == 3 ]]
fixture "$cache/protocol.json"
for method in base sft dpo pnapo flowratio; do
    if [[ $method != base && $method != flowratio ]]; then
        fixture "$root/train/$method/$method/final/pytorch_lora_weights.safetensors"
    fi
    fixture "$cache/$method/checkpoint.json"
    for shard in {0..7}; do
        if [[ $method != flowratio || $shard != 7 ]]; then
            fixture "$cache/$method/scores.shard$shard.jsonl"
        fi
    done
done
if bash submit_tune.sh --full; then exit 1; fi
fixture "$cache/flowratio/scores.shard7.jsonl"
bash submit_tune.sh --check
[[ $(wc -l < "$WORK/calls") == 3 ]]
bash submit_tune.sh --full
[[ $(tail -4 "$WORK/calls" | awk '{print $NF}' | xargs) == "screen confirm test report" ]]
[[ $(wc -l < "$WORK/calls") == 7 ]]
