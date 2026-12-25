#!/bin/bash
set -eo pipefail
set +x
umask 077
cd "$(dirname "$0")"
ENV_NAME="${ENV_NAME:-flowratio_h100}"
export PYTHONNOUSERSITE=1
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
module load Anaconda3
eval "$(conda shell.bash hook)"
if [[ $# == 0 ]]; then
    if ! conda env list | awk '{print $1}' | grep -Fx "$ENV_NAME"; then
        conda create -y -n "$ENV_NAME" python=3.11
    fi
    conda activate "$ENV_NAME"
    python -m pip install --upgrade pip
    python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
    python -m pip install -r requirements-h100.txt
    python -m pip install pytest
    python -m pip check
    # Isolate W&B's protobuf from the HPSv2 stack.
    python -m venv "$CONDA_PREFIX/monitor"
    "$CONDA_PREFIX/monitor/bin/python" -m pip install wandb==0.32.0
    python scripts/prepare_hpsv2_headless.py
    python -m pytest -q tests/test_default.py::test_plan_uses_model_card_sampler
    exit 0
fi
conda activate "$ENV_NAME"
export WORK="${WORK:-$PWD/work}"
export HF_HOME="$WORK/huggingface" HF_HUB_CACHE="$WORK/huggingface/hub" TORCH_HOME="$WORK/torch"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120
mkdir -p "$WORK/runs"
cmd=(python -u run_default.py --task flowratio --runs "$WORK/runs")
case "$1" in
  --download)
    unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
    if [[ -f ${FLOW_KEYS:-$HOME/.config/flowratio/keys.env} ]]; then
        tok=$(python monitor.py --hf)
    else
        read -rsp 'HF read token (hidden): ' tok
    fi
    echo
    tok=${tok%$'\r'}
    [[ $tok == hf_* ]] || exit 2
    HF_TOKEN="$tok" "${cmd[@]}" --download
    unset tok;;
  --verify) ;;
  *) exit 2;;
esac
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "${cmd[@]}" --prepare-only
touch "$WORK/.ready"
echo 'Offline preflight OK. Next: bash commands.txt'
