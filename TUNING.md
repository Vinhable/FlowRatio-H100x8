# FlowRatio-only tuning on FLUX.1-dev

Use this after the original `run_default.py` experiment. The tuner renders only FlowRatio v0.3.3. It never trains, generates, rescores or loads LoRA tensors for Base, SFT, DPO or PNAPO. Their original per-prompt test scores are read only after selection. As usual, rendering a FlowRatio LoRA requires the frozen FLUX.1-dev backbone.

## Run

Use the original checkout location, Slurm environment and absolute `WORK` directory. Keep the original `plan.json`, frozen prompt files, training receipts, checkpoints and model/metric caches. For the final comparison retain `eval_full/cfg3.5_steps50_res1024/` including `protocol.json`, method identities and all score shards for the four references and original FlowRatio. The reference PNGs are unnecessary. Aggregate W&B training logs or the summary tables alone cannot recover paired win rates.

```bash
# From the repository root, after updating the code
export WORK=/absolute/path/to/the/original/work
bash submit_tune.sh
```

One command submits dependent job arrays for screening, confirmation and conditional test generation, then a report job. Each array task needs one H100. Set `TUNE_PARALLEL=2` to cap concurrency at two GPUs, `GPU_TYPE=h200` to change the GPU type, or `CPU_PARTITION=your_partition` for a CPU report. Otherwise the report uses a single GPU allocation for scheduler compatibility. The test tasks exit before loading FLUX if confirmation fails. To avoid reserving test GPUs before seeing the decision, use the two commands below **instead of** the full submission.

```bash
bash submit_tune.sh --dev-only
# After the select job finishes
cat "$WORK/runs/flux_default/tune_v033/selection.json"
# Optional follow-up with the locked choice
bash submit_tune.sh --test-only
```

The run writes to `$WORK/runs/flux_default/tune_v033/`. Rerun the same command after a failed graph has stopped to reuse completed images and scores. The scripts use the existing conda environment and offline caches. Progress goes to Slurm logs. No new W&B or Hugging Face credentials are needed.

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

Choose this before starting the search if the original pair shards are still present and an additional training run is affordable.

```bash
TUNE_TRAIN=1 FLOW_GPUS=2 bash submit_tune.sh
```

This adds exactly one independent v0.3.3 run, initialized from FLUX.1-dev. The peak LR changes from 2e-6 to 3e-6 and the cosine floor from 4e-7 to 6e-7. The trial tests whether a larger update helps. Its benefit must be measured on dev. The original 14,718 training pairs, ranking labels, two epochs, effective batch 8, 500-step warmup, beta 2000, four timesteps, rank 32 and winner control stay fixed. Use two or four training GPUs. Resume with the original rank count for this trial. The new checkpoints and training log live under `tune_v033/lr3/train/flowratio/`. The old checkpoints remain untouched.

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
