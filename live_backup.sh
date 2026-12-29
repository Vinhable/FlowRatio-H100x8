#!/bin/bash
set -eo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
module load Anaconda3
eval "$(conda shell.bash hook)"
conda activate "${ENV_NAME:-flowratio_h100}"
set -u
: "${WORK:?Original absolute WORK required}" "${LIVE_STATE:?Separate state path required}"
[[ "$WORK" == /* && "$LIVE_STATE" == /* && -s "$WORK/runs/flux_default/plan.json" ]] || exit 2
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN WANDB_API_KEY HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
export FLOW_HF_REPO=vinhable/flowratio-backup WANDB_MODE=online
export FLOW_KEYS="${FLOW_KEYS:-$HOME/.config/flowratio/live.env}"
export HF_HUB_CACHE="$LIVE_STATE/hf/hub" WANDB_CACHE_DIR="$LIVE_STATE/wandb-cache"
export WANDB_DATA_DIR="$LIVE_STATE/wandb-data"
export HF_HOME="$LIVE_STATE/hf" WANDB_DIR="$LIVE_STATE" HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=300 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
[[ -x "$CONDA_PREFIX/monitor/bin/python" && -r "$FLOW_KEYS" ]] || exit 2
exec nice -n 15 python -u live_backup.py
