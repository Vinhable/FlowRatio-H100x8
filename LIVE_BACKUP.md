# Live backup for the running FLUX tuning jobs

Keep training job 403221 and its queue untouched. **Do not pull in the running
checkout, resubmit tuning or cancel any training job.** This is a CPU-only
reader. It uses the existing Conda environment and a separate clone, credentials,
cache and logs. Do not run another uploader against the same dataset.

## 1. Start in the original checkout (Bash on the login node)

Use the exact original absolute WORK (the directory containing runs/).
Use a shared persistent location for LIVE_STATE outside WORK. The CPU
partition must reach Hugging Face and W&B and mount both directories.
Ensure scratch space for the largest file or a 2 GiB part, whichever is larger.
Use only a trusted private W&B project and the intended HF account.
Transfer the new two-line keys.env privately first. Do not paste tokens into
commands. The original training credentials are not modified.

```bash
export WORK="${WORK:-$PWD/work}"
export LIVE_STATE="$HOME/flowratio-live-403221"
export FLOW_KEYS="$HOME/.config/flowratio/live.env"
export ENV_NAME="${ENV_NAME:-flowratio_h100}"
export WANDB_PROJECT=flowratio-flux
read -rp 'CPU/transfer partition with Internet: ' CPU_PARTITION
export CPU_PARTITION
read -rp 'Absolute path of the newly received keys.env: ' SOURCE_KEYS

prepare_live() (
  set -eu
  umask 077
  test -n "$CPU_PARTITION"
  test -s "$WORK/runs/flux_default/plan.json"
  test -s "$WORK/runs/flux_default/tune_v033/lr3/plan.json"
  case "$(realpath -m "$LIVE_STATE")/" in "$(realpath "$WORK")/"*) exit 1;; esac
  test -s "$SOURCE_KEYS"
  mkdir -p "$LIVE_STATE" "$(dirname "$FLOW_KEYS")"
  install -m 600 "$SOURCE_KEYS" "$FLOW_KEYS"
  git clone --depth 1 --branch main https://github.com/Vinhable/FlowRatio-H100x8.git "$LIVE_STATE/code"
  test -f "$LIVE_STATE/code/live_backup.sh"
  echo READY
)
prepare_live
```

Only continue after READY. If cloning needs authentication, use your normal
GitHub access to the private repo. Do not put tokens in the clone URL.

## 2. Submit just the sidecar (same shell)

Adjust the time limit/account for the CPU partition if needed. No GPU request
and no Slurm dependency. The job survives disconnects.

```bash
submit_live() (
  set -eu
  cd "$LIVE_STATE/code"
  id=$(sbatch --parsable --export=ALL --partition="${CPU_PARTITION:?}" \
    --job-name=FR-live-backup --ntasks=1 --cpus-per-task=2 --mem=8G \
    --time=48:00:00 --output="$LIVE_STATE/live-%j.log" live_backup.sh)
  echo "${id%%;*}" | tee "$LIVE_STATE/job.id"
)
submit_live
```

If no CPU partition is available, **instead** use an approved persistent
transfer node with Slurm variables unset, not a GPU allocation or a login
node that prohibits long jobs:

```bash
cd "$LIVE_STATE/code" || exit 1
nohup bash live_backup.sh > "$LIVE_STATE/transfer.log" 2>&1 < /dev/null &
```

## 3. Monitor

```bash
export LIVE_STATE="$HOME/flowratio-live-403221"
id=$(cat "$LIVE_STATE/job.id")
squeue -j "$id"
tail -F "$LIVE_STATE/live-$id.log"
# Transfer node alternative: tail -F "$LIVE_STATE/transfer.log"
```

Ctrl+C stops tail only. Look for W&B record counts and HF revision/file counts.
A live count is progress, not proof of completion. W&B replays flushed LR3
training records (not raw terminal output) and polls every minute. HF uploads
available old data and new results to private dataset
`vinhable/flowratio-backup`. The first pass can take hours. Live manifests
are published between batches of uploads. Model caches and credentials are
excluded. Temporary checkpoints pruned before capture may be missed.
A live copy is not a transaction across all files.

After results.json and results.md appear, the reader checks for a stable
snapshot, publishes the regular HF index and W&B results artifact, then
exits with **FINAL BACKUP COMPLETE**. Check the printed revision and artifact.
Missing outputs cannot be recreated by the reader. If the job times out,
repeat the exports and CPU partition prompt in step 1, then repeat step 2
using the same state directory (no clone or credential install). Never run
two copies. If training fails or there is no final report, only live snapshots
are available. To stop only the reader, verify the job name first:

```bash
id=$(cat "$LIVE_STATE/job.id")
if [[ $(squeue -h -j "$id" -o '%j') == FR-live-backup ]]; then
  scancel "$id"
fi
```

## 4. Recovery only — never during active work

Stop all writers and the reader. The original absolute run directory must
be absent. Do not delete it to test restore. Use a trusted revision with
enough space for both downloaded archives and restored files. Re-export
WORK, LIVE_STATE, FLOW_KEYS and ENV_NAME as above. On a permitted transfer node:

```bash
cd "$LIVE_STATE/code"
export FLOW_HF_REPO=vinhable/flowratio-backup
read -rp 'HF revision printed by the sidecar: ' FLOW_REVISION
export FLOW_REVISION
bash run_all.sh restore
```

Only if no final snapshot exists, use this **instead** of the last command:

```bash
FLOW_RESTORE_LIVE=1 bash run_all.sh restore
```

A partial recovery may lack pairs, scores or exact checkpoint/log alignment.
Validate it before any resume. Restore the offline model cache separately.
