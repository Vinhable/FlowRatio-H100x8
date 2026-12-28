# FLUX.1-dev: tune FlowRatio LoRA scales

Use the completed FLUX run. **No training or pair generation is needed.**
Only FlowRatio renders new images. Base, SFT, DPO and PNAPO reuse saved scores.
Do not run `commands.txt` for tuning.

## 1. Check the original run

From the original checkout on the Slurm login node, use the same absolute
`WORK` path and offline caches. Set `ENV_NAME` if the environment is not
`flowratio_h100`. Repeat the exports in each new shell.

```bash
git pull --ff-only origin main
export WORK="${WORK:-$PWD/work}"
export RUN="$WORK/runs/flux_default"
export TUNE="$RUN/tune_v033"
export CACHE="$RUN/eval_full/cfg3.5_steps50_res1024"
```

For a full run, check the files below. Continue only after **Ready**.
Keep the original adapters and per-image scores; W&B summaries cannot
replace them. Original test PNGs are not required.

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

## 2. Submit once

```bash
TUNE_TRAIN=0 GPU_TYPE=h100 TUNE_PARALLEL=8 bash submit_tune.sh --full
```

Each array has eight independent one-GPU tasks. Set `TUNE_PARALLEL=2` to run
at most two at once, or `GPU_TYPE=h200` for H200s. Slurm handles dependencies.

| Stage | Work | New images |
|---|---|---:|
| FR-screen | Compare eight candidates with original FlowRatio on 96 prompts | 864 |
| FR-confirm | Compare the winner with original FlowRatio on 154 fresh prompts | 308 |
| FR-test | Lock the decision, then render the accepted candidate only | 0 or 3,500 |
| FR-report | Compare with cached scores on HPDv2 and OPDv1 separately | 0 |

## 3. Monitor and collect results

Tuning logs go to Slurm, not W&B. Use the IDs printed at submission.

```bash
squeue --me -o "%.18i %.18j %.10T %.12M %R"
ls -lt slurm-FR-*.out | head
cat "$TUNE/selection.json"  # after selection
cat "$TUNE/results.md"      # after FR-report
```

If `selected` is `flowratio`, the original adapter was retained. Test tasks
still receive allocations but skip generation. Otherwise, the selected
schedule runs on 1,500 HPDv2 and 2,000 OPDv1 prompts. Share `selection.json`,
`results.md` and `results.json` from `$TUNE`.

**Recovery:** Check the first failed job with `sacct -j JOB_ID` and its Slurm
log. Once the old jobs stop, repeat the same command to reuse verified work.
If selection is locked and only testing failed, use `bash submit_tune.sh --test-only`.
Restore missing caches or mismatched paths; do not delete manifests or reselect on test data.

## Optional workflows

<details>
<summary>Review the decision before reserving test GPUs</summary>

Instead of `--full`, run:

```bash
TUNE_TRAIN=0 bash submit_tune.sh --dev-only
```

Wait for FR-select, then read `$TUNE/selection.json`. Dev does not need the
original test scores. Restore them before testing or reporting.
For an accepted candidate run `bash submit_tune.sh --test-only`.
If the original won, run `bash run_all.sh tune report` on an allowed CPU node.
Set `CPU_PARTITION` to a valid CPU partition for scheduled selection/reporting;
otherwise each reserves one GPU.

</details>

<details>
<summary>Optional training experiment (not part of inference-only tuning)</summary>

Choose this **before** the first search. Even `python tune_flux.py plan` freezes
the design. Keep all eight original pair shards, images and tensors.

```bash
TUNE_TRAIN=1 FLOW_GPUS=2 GPU_TYPE=h100 bash submit_tune.sh --full
```

This option adds exactly one independent v0.3.3 run, initialized from FLUX.1-dev. The peak LR changes from 2e-6 to 3e-6 and the cosine floor from 4e-7 to 6e-7. The trial tests whether a larger update helps. Its benefit must be measured on dev. The original 14,718 training pairs, ranking labels, two epochs, effective batch 8, 500-step warmup, beta 2000, four timesteps, rank 32 and winner control stay fixed. Use two or four training GPUs. Resume with the original rank count for this trial. The new checkpoints and training log live under `tune_v033/lr3/train/flowratio/`. The old checkpoints remain untouched.

The trial adds three screening arms, epoch 1 at ×1 and epoch 2 at ×1 and ×2.5. There are 1,460 dev renders with the trial or 1,172 by default. No pair generation is scheduled. The first run freezes the candidate list in `design.json`. The optional trial and the default search share one confirmation set and one decision.

</details>

<details>
<summary>LoRA schedules, selection criteria and reporting</summary>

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

## Selection and reporting

1. Recreate the 282 held-out indices using the training split in shard order. Exclude the first 32 used by training validation. Shuffle the remaining 250 with seed 731. None are training rows or benchmark prompts.
2. On 96 prompts, compare each candidate with original FlowRatio using the same initial noise per prompt, seed offset 101. Compute paired WR for PickScore, HPSv2.1, ImageReward, Aesthetic and CLIP ViT-H/14. Ties count as half. Rank by 75% mean WR plus 25% lowest WR across metrics. Break ties by higher mean WR, then arm name. Only the leading challenger advances.
3. On 154 different prompts, use seed offset 102. Keep the challenger only if its mean WR against original FlowRatio is at least 52%, its paired 95% bootstrap lower bound exceeds 50%, it wins at least three metrics and no metric falls below 47%. These are screening criteria. They do not establish superiority over any external baseline.
4. Lock `selection.json` before opening any test scores. Check the original protocol, identities, prompt order, seed, row coverage and finite values. Fingerprint the aligned reference scores in `reference_scores.json`. Missing or inconsistent results stop the comparison. The tuner has no baseline generation fallback.
5. If accepted, render only the selected FlowRatio arm on the original 1,500 HPDv2 then 2,000 OPDv1 prompts at seed 0. The combined order preserves the original global noise indices. If rejected, report the existing FlowRatio results with zero change. Never reselect using test performance.

Read `results.md` for raw means, paired WR against each fixed reference and changes in WR relative to original FlowRatio. `results.json` stores the same data and the original WR for each reference. A change is the difference between two paired win indicators against the same reference on the same prompt, averaged in percentage points. Intervals use 5,000 whole-prompt bootstrap draws per benchmark. They are pointwise intervals and do not adjust for multiple comparisons. Report losses as well as gains. Identify the model as *tuned FlowRatio* and disclose the extra search budget when comparing with fixed baselines.

</details>

<details>
<summary>Deployment example and local tests</summary>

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

</details>
