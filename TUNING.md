# Run FlowRatio v0.3.3 tuning on FLUX.1-dev

**Only FlowRatio generates new images.** The default run uses existing checkpoints and requires no training. Base, SFT, DPO and PNAPO keep their original scores. The tuner never submits a baseline training, generation or scoring job.

For the usual run, complete steps 1 and 2, run **3A once**, then follow steps 4 and 5. Choose 3B if you want to review the dev result before allocating test GPUs. Choose 3C if you want one additional FlowRatio training run.

## 1. Open the original checkout on the Slurm login node

Start Bash in the directory containing `run_all.sh`. Use the same shared filesystem, conda environment and absolute `WORK` path as the completed experiment. A fresh clone contains the code and prompts only.

```bash
git pull --ff-only origin main

# If the original run used the default path, keep this line.
# Otherwise replace it with the absolute path you used for WORK.
export WORK="${WORK:-$PWD/work}"
export RUN="$WORK/runs/flux_default"
export TUNE="$RUN/tune_v033"
export CACHE="$RUN/eval_full/cfg3.5_steps50_res1024"
printf 'Original run = %s\nTuning output = %s\n' "$RUN" "$TUNE"
```

`WORK` is the directory **containing** `.ready`, `huggingface/`, `torch/` and `runs/`. If you change it, set `RUN`, `TUNE` and `CACHE` again. Repeat these exports when you open a new shell.

The job activates `flowratio_h100` through the Anaconda3 module. Export `ENV_NAME` if your original conda environment has a different name. The tuner uses the offline model and scorer caches. No new HF or W&B tokens are needed.

## 2. Check the files before spending GPU time

Run this read-only check from the same shell. It checks file presence without loading test scores or submitting anything. Continue when it prints **Ready**.

```bash
bash -eu <<'CHECK'
command -v sbatch
for f in submit_tune.sh run_all.sh tune_flux.py "$WORK/.ready" "$RUN/plan.json" \
         "$RUN/train/flowratio/completed.json" "$CACHE/protocol.json"; do
    test -f "$f" || { echo "Missing $f"; exit 1; }
done
for step in 1840 3680; do
    f="$RUN/train/flowratio/v033/checkpoint-$step/pytorch_lora_weights.safetensors"
    test -s "$f" || { echo "Missing $f"; exit 1; }
done
for subdir in flowratio/v033 pnapo/pnapo dpo/dpo sft/sft; do
    test -d "$RUN/train/$subdir/final" || { echo "Missing $subdir/final"; exit 1; }
done
for method in base sft dpo pnapo flowratio; do
    for f in "$CACHE/$method/checkpoint.json" "$CACHE/$method"/scores.shard{0..7}.jsonl; do
        test -s "$f" || { echo "Missing or empty $f"; exit 1; }
    done
done
echo "Ready"
CHECK
```

The final comparison needs eight score files per method for the original five methods, including stock FlowRatio. Keep the original checkpoints so their identities can be verified. Original test PNGs are unnecessary. W&B training logs and aggregate tables cannot recover paired wins. Dev-only runs can proceed without the original test scores. If they are archived, defer the reference cache checks until before the test.

## 3. Choose one submission path

Use `submit_tune.sh` for tuning. The separate `commands.txt` starts the original experiment including the baselines.

| Path | Extra training | New dev images | New test images |
|---|---|---:|---:|
| A · Full run | None | 1,172 | 0 or 3,500 |
| B · Review first | None | 1,172 | 0 until the test is submitted |
| C · Include an LR trial | One FlowRatio run | 1,460 | 0 or 3,500 |

### 3A. Recommended · use the saved checkpoints

```bash
TUNE_TRAIN=0 GPU_TYPE=h100 TUNE_PARALLEL=8 bash submit_tune.sh --full
```

This submits four dependent Slurm jobs. The first three are arrays with eight tasks each. Each task uses one GPU. The command returns job IDs immediately. Slurm starts each stage only after the previous stage succeeds.

| Slurm name | Work performed | What to expect |
|---|---|---|
| `FR-screen` | Original FlowRatio and eight candidates on 96 prompts | 864 new images |
| `FR-confirm` | Original FlowRatio and the top candidate on 154 new prompts | 308 new images |
| `FR-test` | Lock the choice, then render only the accepted candidate | 1,500 HPDv2 and 2,000 OPDv1 images, or none |
| `FR-report` | Compare against saved scores | `results.md` and `results.json` |

If confirmation fails, the test tasks still receive allocations but exit before loading FLUX. The report uses the original FlowRatio results. Use 3B to avoid those test allocations.

### 3B. Stop after confirmation and review the decision

```bash
TUNE_TRAIN=0 bash submit_tune.sh --dev-only
```

Wait for `FR-select` to finish. Then inspect the decision in the same shell.

```bash
cat "$TUNE/selection.json"
```

- If `selected` is an arm such as `fr_middle`, the candidate passed. Run the command below to generate its test images and report.
- If `selected` is `flowratio`, the original checkpoint won the decision. No new test images are needed. You can stop here or use the report-only command in step 5.

```bash
bash submit_tune.sh --test-only
```

### 3C. Optional · train one additional FlowRatio LoRA

Choose this **before the first search**. The first run freezes the candidate list in `design.json`. Even `python tune_flux.py plan` creates this file. Once a checkpoint-only design is frozen, the same search cannot add the LR trial.

This path needs the original eight pair shards under `$RUN/pairs/`, including the original pair images and training tensors. It reuses the pairs and leaves all previous checkpoints intact.

```bash
TUNE_TRAIN=1 FLOW_GPUS=2 GPU_TYPE=h100 bash submit_tune.sh --full
```

`FR-lr3` runs first, followed by the same four stages as 3A. To pause after confirmation, replace `--full` with `--dev-only`. See [training settings](#optional-training-trial) below.

### Resource settings

| Variable | Default | Effect |
|---|---|---|
| `GPU_TYPE` | `h100` | Accepts `h100` or `h200` for tuning GPU jobs |
| `TUNE_PARALLEL` | `8` | Concurrent tasks per array, from 1 to 8. Set to 2 for a two-GPU limit during inference |
| `FLOW_GPUS` | `2` | Training GPUs on one node for 3C only. Accepts 2 or 4 |
| `CPU_PARTITION` | Unset | Set to a valid CPU partition for `FR-select` or `FR-report`. Otherwise they reserve one GPU despite using CPU code |

The GPU script defaults to partition `gpu-large` and QoS `priority`. Check these against your cluster's account settings before submission.

## 4. Monitor the jobs

Save the job IDs printed by the submission script. Run these commands from the checkout.

```bash
squeue --me -o "%.18i %.18j %.10T %.12M %R"
ls -lt slurm-FR-*.out | head
```

For a particular job, set `JOB_ID` to the ID printed for that stage. The array parent ID shows all its tasks in accounting.

```bash
read -rp "Slurm job ID: " JOB_ID
sacct -j "$JOB_ID" --format=JobID,JobName,State,Elapsed,ExitCode
```

To follow a running task, use `tail -F` with its actual `slurm-FR-*.out` filename. Press Ctrl+C to stop following the log. A pending `Dependency` is expected while upstream jobs run. An empty queue can also mean a job failed, so check `sacct` and the output files.

## 5. Read the result

After `FR-report` completes, run the following.

```bash
cat "$TUNE/selection.json"
cat "$TUNE/results.md"
```

| File under `$TUNE` | What it tells you |
|---|---|
| `design.json` | Frozen prompt indices, checkpoints, LoRA schedules and decision thresholds |
| `screen.json` | Ranking scores against stock FlowRatio for each challenger |
| `selection.json` | Candidate, accepted arm, confirmation WR, checks and deployment settings |
| `reference_scores.json` | Fingerprints of the original scores after selection |
| `results.md` | Separate HPDv2 and OPDv1 tables of means, WR and WR changes with 95% intervals |
| `results.json` | Numeric results including stock FlowRatio WR for each baseline |
| `test/cfg3.5_steps50_res1024/<selected>/` | New test images and scores only when a challenger passed |

The dev WR in `selection.json` is against **original FlowRatio**. To see whether tuning beat PNAPO, read the `pnapo` row in each benchmark's WR table in `results.md`. A WR above 50% favors the selected FlowRatio model. A positive WR change means it beat that baseline more often than original FlowRatio did. These are separate questions.

**Report only.** If all required scores exist, the following runs the CPU report without scheduling inference. Use a node where CPU reporting is allowed and the same environment is available.

```bash
bash run_all.sh tune report
```

## 6. Recover from an interrupted run

- Check `sacct` and the first failed stage's Slurm log. Wait until the old jobs have stopped before resubmitting into the same `WORK`.
- Repeat the original command to reuse verified checkpoints, images and scores. For 3C retain the same `FLOW_GPUS` count. If only the test failed after a locked decision, use `bash submit_tune.sh --test-only`.
- For missing or inconsistent reference scores, restore the original cache and checkpoint paths. The tuner stops on a cache mismatch.
- For a plan, protocol or checkpoint mismatch, check the original absolute `WORK`, PyTorch version, prompt files and checkpoint identities. Preserve the manifests and the selected arm when resuming.
- If `selection.json` is missing after screening, check `FR-confirm` and then `FR-select` for 3B or `FR-test` for 3A. The screening job alone does not make the decision.

## What changes

The original run used HPSv2.1 pair labels. High pair accuracy does not establish a gain in image quality across all five scorers. The search changes only which FlowRatio checkpoint is loaded and how strongly its LoRA update contributes at each sampling step. No other adapter is mixed in. All renders keep 1024 × 1024, BF16, 50 steps, T5 length 512 and FLUX distilled guidance 3.5. A LoRA multiplier is independent of guidance.

| Arm | Checkpoint | Steps 1–10 | 11–40 | 41–50 |
|---|---:|---:|---:|---:|
| Original FlowRatio | 3680 | 1 | 1 | 1 |
| fr_e1_x2 | 1840 | 2 | 2 | 2 |
| fr_e1_x4 | 1840 | 4 | 4 | 4 |
| fr_x1p5 | 3680 | 1.5 | 1.5 | 1.5 |
| fr_x2p5 | 3680 | 2.5 | 2.5 | 2.5 |
| fr_x4p5 | 3680 | 4.5 | 4.5 | 4.5 |
| fr_early | 3680 | 4 | 2 | 1 |
| fr_middle | 3680 | 1 | 4 | 1 |
| fr_late | 3680 | 1 | 2 | 4 |

The multipliers are absolute relative to each layer's saved scaling. Every batch restores the initial scaling, including on exceptions. The full 50-step schedule is part of the image cache identity.

### Optional training trial

Path 3C adds exactly one independent v0.3.3 run, initialized from FLUX.1-dev. The peak LR changes from 2e-6 to 3e-6 and the cosine floor from 4e-7 to 6e-7. The trial tests whether a larger update helps. Its benefit must be measured on dev. The original 14,718 training pairs, ranking labels, two epochs, effective batch 8, 500-step warmup, beta 2000, four timesteps, rank 32 and winner control stay fixed. Use two or four training GPUs. Resume with the original rank count for this trial. The new checkpoints and training log live under `tune_v033/lr3/train/flowratio/`. The old checkpoints remain untouched.

The trial adds three screening arms, epoch 1 at ×1 and epoch 2 at ×1 and ×2.5. There are 1,460 dev renders with the trial or 1,172 by default. No pair generation is scheduled. The first run freezes the candidate list in `design.json`. The optional trial and the default search share one confirmation set and one decision.

## Selection and reporting

1. Recreate the 282 held-out indices using the training split in shard order. Exclude the first 32 used by training validation. Shuffle the remaining 250 with seed 731. None are training rows or benchmark prompts.
2. On 96 prompts, compare each candidate with original FlowRatio using the same initial noise per prompt, seed offset 101. Compute paired WR for PickScore, HPSv2.1, ImageReward, Aesthetic and CLIP ViT-H/14. Ties count as half. Rank by 75% mean WR plus 25% lowest WR across metrics. Break ties by higher mean WR, then arm name. Only the leading challenger advances.
3. On 154 different prompts, use seed offset 102. Keep the challenger only if its mean WR against original FlowRatio is at least 52%, its paired 95% bootstrap lower bound exceeds 50%, it wins at least three metrics and no metric falls below 47%. These are screening criteria. They do not establish superiority over any external baseline.
4. Lock `selection.json` before opening any test scores. Check the original protocol, identities, prompt order, seed, row coverage and finite values. Fingerprint the aligned reference scores in `reference_scores.json`. Missing or inconsistent results stop the comparison. The tuner has no baseline generation fallback.
5. If accepted, render only the selected FlowRatio arm on the original 1,500 HPDv2 then 2,000 OPDv1 prompts at seed 0. The combined order preserves the original global noise indices. If rejected, report the existing FlowRatio results with zero change. Never reselect using test performance.

Read `results.md` for raw means, paired WR against each fixed reference and changes in WR relative to original FlowRatio. `results.json` stores the same data and the original WR for each reference. A change is the difference between two paired win indicators against the same reference on the same prompt, averaged in percentage points. Intervals use 5,000 whole-prompt bootstrap draws per benchmark. They are pointwise intervals and do not adjust for multiple comparisons. Report losses as well as gains. Identify the model as *tuned FlowRatio* and disclose the extra search budget when comparing with fixed baselines.

## Reuse the selected adapter

The `deployment` entry in `selection.json` records the resolved adapter directory, FLUX revision, sampler settings and all 50 multipliers. For a pipeline loaded at that revision with no other LoRAs, the same schedule can be reused for a single new prompt.

```python
import json
import os
from pathlib import Path

from pv01.flux_lora import scheduled_lora
from pv01.sd3 import load_pipeline, local_lora_kwargs

decision = Path(os.environ["WORK"]) / "runs/flux_default/tune_v033/selection.json"
cfg = json.loads(decision.read_text())["deployment"]
pipe = load_pipeline(cfg["model"], cfg["revision"], "cuda", local_files_only=True)
path = cfg["checkpoint"]
pipe.load_lora_weights(path, **local_lora_kwargs(path))
with scheduled_lora(pipe, cfg["scales"]) as schedule:
    image = pipe("A lighthouse at dawn", num_inference_steps=cfg["steps"],
                 height=cfg["resolution"], width=cfg["resolution"],
                 guidance_scale=cfg["guidance_scale"],
                 max_sequence_length=cfg["max_sequence_length"], **schedule).images[0]
image.save("sample.png")
```

Run this snippet in the project environment with the same model cache and the path to the tuning decision. It uses fresh noise. Use the job pipeline for benchmark seeds.

## Local checks

```bash
python -m pytest -q tests/test_tune_flux.py
```

These tests use a small FLUX transformer, synthetic scores and the repository's frozen prompts. They check step scaling, restoration, cache invalidation, selection, rejection, optional training arguments and separate benchmark reports without downloading the full model.
