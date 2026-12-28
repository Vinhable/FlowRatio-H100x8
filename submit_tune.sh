#!/bin/bash
# Submit from the checkout used for the original default FLUX run.
set -euo pipefail
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN WANDB_API_KEY
export WORK="${WORK:-$PWD/work}"
root="$WORK/runs/flux_default"
mode=${1:---full}
case "$mode" in
    --full|--dev-only|--test-only) ;;
    *) echo 'Usage: bash submit_tune.sh [--full | --dev-only | --test-only]' >&2; exit 2;;
esac
gpu=${GPU_TYPE:-h100}
limit=${TUNE_PARALLEL:-8}
[[ $gpu =~ ^h[12]00$ && $limit =~ ^[1-8]$ ]] || { echo 'Use GPU_TYPE=h100|h200 and TUNE_PARALLEL=1..8'; exit 2; }
[[ -f "$WORK/.ready" && -f "$root/plan.json" && -f tune_flux.py ]] || { echo 'Check WORK and the current directory'; exit 1; }
[[ -s "$root/train/flowratio/completed.json" ]] || { echo 'Missing FlowRatio receipt'; exit 1; }

submit() {
    local id
    id=$(sbatch --parsable --kill-on-invalid-dep=yes "$@")
    id=${id%%;*}
    [[ $id =~ ^[0-9]+$ ]] || return 1
    echo "$id $*" >&2
    echo "$id"
}

dep=()
array=(--gpus="$gpu:1" --array="0-7%$limit")
if [[ $mode != --test-only ]]; then
    [[ ${TUNE_TRAIN:-0} == 0 || ${TUNE_TRAIN:-0} == 1 ]] || exit 2
    if [[ ${TUNE_TRAIN:-0} == 1 ]]; then
        export FLOW_GPUS=${FLOW_GPUS:-2}
        [[ $FLOW_GPUS == 2 || $FLOW_GPUS == 4 ]] || exit 2
        if [[ -f "$root/tune_v033/design.json" && ! -f "$root/tune_v033/lr3/plan.json" ]]; then
            echo 'Choose the optional LR trial before the first dev run' >&2
            exit 1
        fi
        lr=$(submit --job-name=FR-lr3 --nodes=1 --ntasks=1 --mem=256G --gpus="$gpu:$FLOW_GPUS" run_all.sh tune train)
        dep=(--dependency="afterok:$lr")
    fi
    screen=$(submit --job-name=FR-screen "${dep[@]}" "${array[@]}" run_all.sh tune screen)
    confirm=$(submit --job-name=FR-confirm --dependency="afterok:$screen" "${array[@]}" run_all.sh tune confirm)
    dep=(--dependency="afterok:$confirm")
else
    [[ -s "$root/tune_v033/selection.json" ]] || { echo 'Run --dev-only first'; exit 1; }
fi

last=select
if [[ $mode != --dev-only ]]; then
    test_id=$(submit --job-name=FR-test "${dep[@]}" "${array[@]}" run_all.sh tune test)
    dep=(--dependency="afterok:$test_id")
    last=report
fi

if [[ -n ${CPU_PARTITION:-} ]]; then
    submit --job-name="FR-$last" "${dep[@]}" --partition="$CPU_PARTITION" --cpus-per-task=4 --mem=32G \
        --time=01:00:00 --output='slurm-%x-%j.out' --wrap="bash run_all.sh tune $last"
else
    submit --job-name="FR-$last" "${dep[@]}" --gpus="$gpu:1" --time=01:00:00 run_all.sh tune "$last"
fi
