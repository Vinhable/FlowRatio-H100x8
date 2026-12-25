#!/bin/bash
#SBATCH --partition=gpu-large
#SBATCH --qos=priority
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the package root}"
exec bash run_all.sh report
