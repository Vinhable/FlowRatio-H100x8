#!/bin/bash
#SBATCH --partition=gpu-large
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-gpu=8
#SBATCH --time=240:00:00
#SBATCH --mem=128G
#SBATCH --qos=priority
#SBATCH --output=slurm-%x-%j.out
#SBATCH --open-mode=append

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN WANDB_API_KEY
module load Anaconda3
eval "$(conda shell.bash hook)"
conda activate "${ENV_NAME:-flowratio_h100}"
set -u
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 WANDB_MODE="${WANDB_MODE:-online}"
export WORK="${WORK:-$PWD/work}"
export HF_HOME="$WORK/huggingface" HF_HUB_CACHE="$WORK/huggingface/hub" TORCH_HOME="$WORK/torch"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
task=${1:?pairs | train | eval | baselines | report | tune}
method=${2:-}
idx=${SLURM_ARRAY_TASK_ID:-}
export FLOW_PYTHON="$CONDA_PREFIX/bin/python"
case "$task" in
  backup|restore)
    unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
    export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=300
    if [[ $task == restore ]]; then exec python -u backup.py restore; fi
    exec python -u backup.py save;;
  tune)
    args=("$method" --runs "$WORK/runs")
    case "$method" in
      screen|confirm|test) args+=(--shard "${idx:?use --array=0-7}");;
      train|plan|select|report) ;;
      *) exit 2;;
    esac
    if [[ $method == plan ]]; then exec python -u tune_flux.py "${args[@]}"; fi
    exec "$CONDA_PREFIX/monitor/bin/python" -u monitor.py --task tune --phase "$method" "${args[@]:1}";;
  pairs) args=(--task pairs --shard "${idx:?use --array=0-7}");;
  train) args=(--task "${method:?method required}" --phase train);;
  eval) args=(--task "${method:?method required}" --phase eval --shard "${idx:?array required}");;
  baselines)
    names=(pnapo dpo sft)
    : "${idx:?use --array=0-23%6}"
    args=(--task "${names[idx/8]}" --phase eval --shard "$((idx%8))");;
  report) args=(--task report);;
  *) exit 2;;
esac
echo "$(date -Is) $(hostname) $WORK ${args[*]}"
if [[ $task != report ]]; then
  export EXPECTED_GPUS=1
  if [[ $task == train && $method == flowratio ]]; then
    export FLOW_GPUS=${FLOW_GPUS:-2}
    [[ $FLOW_GPUS == 2 || $FLOW_GPUS == 4 ]] || exit 2
    export EXPECTED_GPUS="$FLOW_GPUS"
  fi
  python -c 'import os,torch; assert torch.cuda.device_count()==int(os.environ["EXPECTED_GPUS"]) and torch.cuda.is_bf16_supported(), "Unexpected count or missing BF16 GPU"; print(torch.cuda.get_device_name())'
fi
exec "$CONDA_PREFIX/monitor/bin/python" -u monitor.py --model flux --runs "$WORK/runs" "${args[@]}"
