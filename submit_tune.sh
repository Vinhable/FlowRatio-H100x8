#!/bin/bash
# Submit from the checkout used for the original default FLUX run.
set -euo pipefail
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN WANDB_API_KEY
export WORK="${WORK:-$PWD/work}"
root="$WORK/runs/flux_default"
mode=${1:---full}
case "$mode" in
    --full|--dev-only|--test-only|--check) ;;
    *) echo 'Usage: bash submit_tune.sh [--full | --dev-only | --test-only | --check]' >&2; exit 2;;
esac
gpu=${GPU_TYPE:-h100}
limit=${TUNE_PARALLEL:-8}
[[ $gpu =~ ^h[12]00$ && $limit =~ ^[1-8]$ ]] || { echo 'Use GPU_TYPE=h100|h200 and TUNE_PARALLEL=1..8'; exit 2; }
# Check file metadata only. Test scores must stay unread until selection is locked.
require_file() {
    [[ -f "$1" && -s "$1" ]] || { echo "Missing or empty: $1" >&2; exit 1; }
}
command -v sbatch >/dev/null || { echo 'Run on a Slurm login node' >&2; exit 1; }
[[ $WORK == /* && -f "$WORK/.ready" ]] || { echo 'Set WORK to the original absolute path containing .ready' >&2; exit 1; }
for f in run_all.sh tune_flux.py "$root/plan.json" "$root/train/flowratio/completed.json"; do
    require_file "$f"
done
adapter="$root/train/flowratio/v033"
for step in 1840 3680; do
    require_file "$adapter/checkpoint-$step/pytorch_lora_weights.safetensors"
done
[[ "$adapter/final" -ef "$adapter/checkpoint-3680" ]] || { echo "Expected $adapter/final to point to checkpoint-3680" >&2; exit 1; }
if [[ $mode != --dev-only ]]; then
    cache="$root/eval_full/cfg3.5_steps50_res1024"
    require_file "$cache/protocol.json"
    for method in pnapo dpo sft; do
        require_file "$root/train/$method/$method/final/pytorch_lora_weights.safetensors"
    done
    for method in base sft dpo pnapo flowratio; do
        require_file "$cache/$method/checkpoint.json"
        for shard in {0..7}; do
            require_file "$cache/$method/scores.shard$shard.jsonl"
        done
    done
fi
# A test-only retry never schedules training or needs the original pairs.
train_lr=0
if [[ $mode != --test-only ]]; then
    train_lr=${TUNE_TRAIN:-1}
    [[ $train_lr == 0 || $train_lr == 1 ]] || { echo 'Use TUNE_TRAIN=0 or 1' >&2; exit 2; }
    trial="$root/tune_v033/lr3"
    if [[ $train_lr == 1 ]]; then
        export FLOW_GPUS=${FLOW_GPUS:-2}
        [[ $FLOW_GPUS == 2 || $FLOW_GPUS == 4 ]] || { echo 'Use FLOW_GPUS=2 or 4' >&2; exit 2; }
        if [[ -f "$root/tune_v033/design.json" && ! -f "$trial/plan.json" ]]; then
            echo 'Frozen checkpoint-only design: resume with TUNE_TRAIN=0 or use a separate WORK.' >&2
            exit 1
        fi
        if [[ -s "$trial/train/flowratio/completed.json" ]]; then
            require_file "$trial/plan.json"
            train_lr=0
            echo 'Reusing completed LR trial' >&2
        else
            for shard in {00..07}; do
                for file in info.json prompts.jsonl prompt_embeds.npy pooled.npy x0_w.npy x0_l.npy delta_r.npy; do
                    require_file "$root/pairs/shard_$shard/$file"
                done
            done
        fi
    fi
fi
export FLOW_HF_REPO=${FLOW_HF_REPO:?Set owner/private-dataset for backups}
[[ $FLOW_HF_REPO =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ && ${WANDB_MODE:-online} == online ]] || exit 2
if [[ $mode == --check ]]; then
    echo "Ready: $root"
    exit 0
fi

submit() {
    local id
    id=$(sbatch --parsable --kill-on-invalid-dep=yes "$@")
    id=${id%%;*}
    [[ $id =~ ^[0-9]+$ ]] || return 1
    echo "$id $*" >&2
    echo "$id"
}

backup_stage() {
    local opts=(--gpus="$gpu:1")
    if [[ -n ${CPU_PARTITION:-} ]]; then
        opts=(--partition="$CPU_PARTITION" --cpus-per-task=4 --mem=32G --output='slurm-%x-%j.out' --wrap="bash run_all.sh backup")
    else
        opts+=(run_all.sh backup)
    fi
    local id
    id=$(submit --job-name="FR-save-$1" "${dep[@]}" --time=24:00:00 "${opts[@]}")
    dep=(--dependency="afterok:$id")
}

if [[ $mode == --test-only ]]; then
    require_file "$root/tune_v033/selection.json"
fi
dep=()
backup_stage original
array=(--gpus="$gpu:1" --array="0-7%$limit")
if [[ $mode != --test-only ]]; then
    if [[ $train_lr == 1 ]]; then
        lr=$(submit --job-name=FR-lr3 "${dep[@]}" --nodes=1 --ntasks=1 --mem=256G --gpus="$gpu:$FLOW_GPUS" run_all.sh tune train)
        dep=(--dependency="afterok:$lr")
        backup_stage lr3
    fi
    screen=$(submit --job-name=FR-screen "${dep[@]}" "${array[@]}" run_all.sh tune screen)
    dep=(--dependency="afterok:$screen")
    backup_stage screen
    confirm=$(submit --job-name=FR-confirm "${dep[@]}" "${array[@]}" run_all.sh tune confirm)
    dep=(--dependency="afterok:$confirm")
    backup_stage confirm
fi

last=select
if [[ $mode != --dev-only ]]; then
    test_id=$(submit --job-name=FR-test "${dep[@]}" "${array[@]}" run_all.sh tune test)
    dep=(--dependency="afterok:$test_id")
    backup_stage test
    last=report
fi

if [[ -n ${CPU_PARTITION:-} ]]; then
    finish=$(submit --job-name="FR-$last" "${dep[@]}" --partition="$CPU_PARTITION" --cpus-per-task=4 --mem=32G \
        --time=01:00:00 --output='slurm-%x-%j.out' --wrap="bash run_all.sh tune $last")
else
    finish=$(submit --job-name="FR-$last" "${dep[@]}" --gpus="$gpu:1" --time=01:00:00 run_all.sh tune "$last")
fi
dep=(--dependency="afterok:$finish")
backup_stage "$last"
