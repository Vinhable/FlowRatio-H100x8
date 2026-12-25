# FlowRatio · FLUX.1-dev on Slurm (up to 8 H100)

Uses 15,000 training prompts to generate 30,000 images and 15,000 preference
pairs. Trains four independent rank-32 LoRAs on 14,718 pairs for two epochs
(3,680 updates each); 282 pairs are held out. Evaluates FLUX.1-dev Base,
FlowRatio, PNAPO, DPO, and SFT on the same 1,500 HPDv2 and 2,000 OPDv1 prompts.
Generation and evaluation use 1024 px, 50 steps, BF16, distilled guidance 3.5.

| Method | Pairs/GPU | Accumulation | Activation checkpointing |
|---|---:|---:|---|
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
scp FlowRatio_4GPU_train.zip USER@LOGIN:~/
# On the login node:
cd /path/to/your/project
unzip ~/FlowRatio_4GPU_train.zip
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
Diffusers 0.35.2). Internet is needed only to install and fetch assets.

```bash
export WORK=/path/to/shared/flowratio-h100x8-work
bash setup_env.sh
bash setup_env.sh --download
```

At the hidden prompt, paste the Hugging Face read token already authorized for
FLUX.1-dev. The script passes it only to the download process; no login token is
written to disk or included in a Slurm job. Do not paste it into a shell command,
commit it, or send it with the archive. If another person runs the job, pre-stage
authorized weights rather than forwarding your personal token.
If the exact FLUX snapshot and scorer assets are already in the shared cache,
run `bash setup_env.sh --verify` instead. GPU tasks load from the offline cache.
W&B is disabled; all logs are local to the server, so no API key is required.

## Submit and monitor

```bash
bash commands.txt
squeue --me
tail -F "$WORK/runs/flux_default/train/flowratio/log.jsonl"
```

Eight one-GPU generation shards precede training. FlowRatio uses a single
four-H100 node (one Slurm task, four torchrun ranks, 256 GB host RAM).
Three one-GPU baseline jobs and one Base eval worker can overlap with it.
Baseline eval uses up to four workers, then FlowRatio eval uses eight.
The final six pairs split 2/2/1/1; main and winner gradients are weighted by
sample count and synchronized before the winner correction and clipping.
Use a NEW WORK directory, not a single-GPU run. Resume with four ranks only.
To retry FlowRatio alone after the previous job stops:
`sbatch --nodes=1 --ntasks=1 --gpus=h100:4 --mem=256G run_all.sh train flowratio`.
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

The four-rank path needs a real H100/NCCL pilot before estimating throughput.
Run `python -m pytest -q tests/test_four.py` to test checkpoint restoration on CPU.
