# FlowRatio · FLUX.1-dev on Slurm (up to 8 H100)

Uses 15,000 training prompts to generate 30,000 images and 15,000 preference
pairs. Trains four independent rank-32 LoRAs on 14,718 pairs for two epochs
(3,680 updates each); 282 pairs are held out. Evaluates FLUX.1-dev Base,
FlowRatio, PNAPO, DPO, and SFT on the same 1,500 HPDv2 and 2,000 OPDv1 prompts.
Generation and evaluation use 1024 px, 50 steps, BF16, distilled guidance 3.5.

**Already have the FLUX run?** Use [FlowRatio-only tuning](TUNING.md) to train one higher-LR
FlowRatio adapter and compare it with the saved adapters. Run `bash submit_tune.sh` from the checkout with the original
`WORK`. The tuner reuses the four baseline score caches. Only FlowRatio generates
images. Use `TUNE_TRAIN=0` for inference only.

| Method | Pairs/GPU | Accumulation | Activation checkpointing |
|---|---:|---:|---|
| FlowRatio (2 ranks) | 2 | 2 | On |
| FlowRatio (4 ranks) | 2 | 1 | On |
| PNAPO, DPO | 2 | 4 | On |
| SFT | 1 | 8 | Off; retry once with it on if OOM |

Effective batch 8; the last update each epoch uses 6 pairs. Larger microbatches
did not materially improve the benchmark and would require changing how the
partial final batch is handled. The sampler uses the smoke-tested generation
image batch 4, eval image batch 2, and scorer batch 16.

## Transfer or push

Send the archive as-is, or copy it via SSH and extract on the server:

```bash
scp FlowRatio_Slurm.zip USER@LOGIN:~/
# On the login node:
cd /path/to/your/project
unzip ~/FlowRatio_Slurm.zip
cd FlowRatio_H100x8
```

To publish the code to an **empty private repository**, run inside the extracted
package. Replace the remote URL with your repository. Do not copy credentials
or work data into this folder.

```bash
git init -b main
git add .
git diff --cached --stat
git commit -m "Prepare FlowRatio FLUX for 8 H100 Slurm"
git remote add origin git@github.com:OWNER/REPO.git
git push -u origin main
```

## Set up on the login node

Use a persistent shared filesystem accessible at the same absolute path on all
compute nodes; budget roughly 350 GB or more and verify your quota. The env
defaults to `flowratio_h100` (Python 3.11, PyTorch 2.6.0 + CUDA 12.4,
Diffusers 0.35.2). Live W&B logging also requires Internet access.

```bash
export WORK=/path/to/shared/flowratio-h100x8-work
bash setup_env.sh
```

## Credentials and W&B

Before download, put the two-line credentials file OUTSIDE the checkout, on a
private shared path readable only by the job owner. Do not commit it or pass
keys as command arguments. Example (replace the source path):

```bash
mkdir -p ~/.config/flowratio
install -m 600 /private/path/keys.env ~/.config/flowratio/keys.env
bash setup_env.sh --download
export WANDB_PROJECT=flowratio-flux
export FLOW_GROUP=experiment-01
```

The file contains HF_TOKEN and WANDB_API_KEY, one NAME=value per line, no quotes.
HF is used only for the initial download; use --verify for a populated cache.
The monitor runs in an isolated environment to avoid a protobuf conflict.
Each Slurm job gets a W&B run. Training logs include rank-zero metrics, ETA,
checkpoint events and GPU telemetry. The report job logs aggregate scores.
Compute nodes need outbound access to W&B for live monitoring. For disconnected
nodes export WANDB_MODE=offline before submission. Sync from the login node
after activating the conda environment and logging into W&B:
`"$CONDA_PREFIX/monitor/bin/wandb" sync "$WORK"/runs/flux_default/wandb/offline-run-*`.
Local Slurm logs remain available.

## Submit and monitor

```bash
GPU_TYPE=h100 FLOW_GPU_TYPE=h200 bash commands.txt
squeue --me
tail -F "$WORK/runs/flux_default/train/flowratio/log.jsonl"
```

Select h100 or h200 independently for single-GPU jobs (GPU_TYPE) and
the single-node FlowRatio job (FLOW_GPU_TYPE, defaults to GPU_TYPE). Both default
to H100. These are requests, not automatic hardware failover. Pair and eval
arrays use one GPU per task. Each baseline trains on one GPU; FlowRatio uses
2 GPUs by default. For a **new graph** use `FLOW_GPUS=4 bash commands.txt`.
Both sizes use two pairs per GPU and effective batch 8 (last six weighted
by actual count). The shared plan remains a two-rank template; train/flowratio/args.json
records actual settings. Resume only with the original rank count after the
previous job stops, e.g. for four H100s:
`FLOW_GPUS=4 sbatch --nodes=1 --ntasks=1 --gpus=h100:4 --mem=256G run_all.sh train flowratio`.
For a live queue see [Switching pending training](SWITCH.md).
Each GPU has 8 CPU cores. The report is CPU-only code; export `CPU_PARTITION` if the
site has a CPU partition accepting the configured QoS, otherwise its job uses a
standard H100 allocation for compatibility.

Keep the same WORK, code, and environment to resume. Completed pair and eval
shards reuse cached work. Recovery checkpoints are saved every 50 updates;
every 250 and epoch boundaries 1840/3680 are retained. Logs and run state live in
`$WORK/runs/flux_default`. Reports and image sheets are under
`eval_full/cfg3.5_steps50_res1024/` inside that run directory.

If a task fails, check its log; rerun the failed task or array indices from
`commands.txt` with the obsolete dependencies removed, then resubmit affected
downstream tasks with the new job IDs. Alternatively, after all old jobs have
stopped, submit the full graph again to reuse verified work. Do not submit
duplicate graphs against the same WORK concurrently.

Throughput estimation needs a real H100/NCCL pilot.
Run `python -m pytest -q tests/test_four.py` to test checkpoint restoration on CPU.
