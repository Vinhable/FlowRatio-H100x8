# Switch only pending FlowRatio training to four H100s

Run each block separately in Bash. Stop on any error. Never rerun commands.txt
on a live graph. Start in the original checkout, with the same WORK, FLOW_KEYS,
Conda and W&B settings. Do not pull into the running checkout.

```bash
export WORK=$(realpath "${WORK:-$PWD/work}")
test -f "$WORK/runs/flux_default/plan.json" && test -f "$WORK/.ready" && echo READY
squeue --me -o '%.20i %.20j %.12T %.50E %Z'
git fetch origin main && git worktree add --detach ../flowratio-4gpu FETCH_HEAD && cd ../flowratio-4gpu
```

Confirm READY, same work path, and that 396614 is the active pairs array.
If ONLY pairs was submitted, with no training scheduled or automatic submitter,
use this once (this submits training only, not evaluation), then stop:

```bash
FLOW_GPUS=4 sbatch --nodes=1 --ntasks=1 --gpus=h100:4 --mem=256G --job-name=FR4-train --dependency=afterok:396614 run_all.sh train flowratio
```

Otherwise, use the following ONLY for the standard commands.txt graph.
Check IDs and commands, not just names. OLD must be never-started PENDING
train flowratio depending only on pairs. EVAL must be its only dependent,
a pending array depending on OLD and OTHER (baseline evaluation). If training
has started, leave it alone. For custom dependencies stop and review manually.

```bash
read -rp 'FR-train ID, FR-eval array ID, FR-baselines array ID: ' OLD EVAL OTHER
scontrol show job "$OLD"
squeue -r -j "$EVAL" -o '%i %T %E'
```

Stage replacement. If any check fails, inspect the queue before proceeding.
If OLD was held and no dependency changed, release OLD to restore scheduling
(leave any replacement held until removed).

```bash
stage_four() {
  [[ $OLD =~ ^[0-9]+$ && $OLD != 396614 ]] || return 1
  [[ $(squeue -h -j "$OLD" -o '%j:%T') == FR-train:PENDING ]] || return 1
  scontrol hold "$OLD" || return 1
  [[ $(squeue -h -j "$OLD" -o '%T:%Q') == PENDING:0 ]] || return 1
  [[ ! -e "$WORK/runs/flux_default/train/flowratio" ]] || return 1
  NEW=$(FLOW_GPUS=4 sbatch --parsable --hold --nodes=1 --ntasks=1 --gpus=h100:4 --mem=256G --job-name=FR4-train --dependency=afterok:396614 run_all.sh train flowratio) || return 1
  NEW=${NEW%%;*}
  [[ $NEW =~ ^[0-9]+$ ]] && echo "Held replacement: $NEW"
}
stage_four
```

Only after successful staging, rewire the pending array. Keep the report ID unchanged.

```bash
scontrol update JobId="${EVAL:?}" Dependency="afterok:${NEW:?}:${OTHER:?}"
squeue -r -j "$EVAL" -o '%i %T %E'
squeue --me -o '%i %j %T %E'
```

Verify ALL eight eval tasks depend on NEW and OTHER and none reference OLD.
If not, stop with both training jobs held. Invalid dependencies may cancel jobs.
If the site has an eight-GPU limit, check available capacity first: the original
array throttles allow up to ten concurrent GPU requests after this switch.
Only when verified, release NEW and retire just the held pending OLD:

```bash
[[ $(squeue -h -j "$OLD" -o '%j:%T:%Q') == FR-train:PENDING:0 ]] &&
  scontrol release "${NEW:?}" && scancel --state=PENDING "${OLD:?}"
squeue --me -o '%i %j %T %E'
```
