#!/usr/bin/env bash
# Run from the checkout. All submissions are intercepted, even on Slurm.
set -euo pipefail
export WORK=$(mktemp -d)
root="$WORK/runs/flux_default"
cache="$root/eval_full/cfg3.5_steps50_res1024"
adapter="$root/train/flowratio/v033"
export TUNE_TRAIN=0 GPU_TYPE=h100 TUNE_PARALLEL=8
unset CPU_PARTITION
export FLOW_HF_REPO=test/private WANDB_MODE=online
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
[[ $(wc -l < "$WORK/calls") == 7 ]]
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
[[ $(wc -l < "$WORK/calls") == 7 ]]
bash submit_tune.sh --full
[[ $(tail -9 "$WORK/calls" | awk '{print $NF}' | xargs) == "backup screen backup confirm backup test backup report backup" ]]
[[ $(wc -l < "$WORK/calls") == 16 ]]
unset TUNE_TRAIN FLOW_GPUS
if bash submit_tune.sh --full; then exit 1; fi
[[ $(wc -l < "$WORK/calls") == 16 ]]
for shard in {00..07}; do
    for file in info.json prompts.jsonl prompt_embeds.npy pooled.npy x0_w.npy x0_l.npy delta_r.npy; do
        fixture "$root/pairs/shard_$shard/$file"
    done
done
bash submit_tune.sh --check
[[ $(wc -l < "$WORK/calls") == 16 ]]
bash submit_tune.sh --full
[[ $(wc -l < "$WORK/calls") == 27 ]]
[[ $(tail -11 "$WORK/calls" | awk '{print $NF}' | xargs) == "backup train backup screen backup confirm backup test backup report backup" ]]
grep -q 'FR-lr3 .*--gpus=h100:2' "$WORK/calls"
tail -9 "$WORK/calls" | grep -q 'FR-screen --dependency=afterok:'
fixture "$root/tune_v033/design.json"
if bash submit_tune.sh --full; then exit 1; fi
fixture "$root/tune_v033/lr3/plan.json"
fixture "$root/tune_v033/lr3/train/flowratio/completed.json"
bash submit_tune.sh --full
[[ $(wc -l < "$WORK/calls") == 36 ]]
fixture "$root/tune_v033/selection.json"
bash submit_tune.sh --test-only
[[ $(wc -l < "$WORK/calls") == 41 ]]
