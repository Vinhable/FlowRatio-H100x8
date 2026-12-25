"""One W&B run per Slurm job/shard. Never pass API credentials to training workers."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def key(name):
    path = Path(os.getenv("FLOW_KEYS", "~/.config/flowratio/keys.env")).expanduser()
    if path.stat().st_mode & 0o077:
        raise PermissionError("Restrict the credentials file with chmod 600")
    value = next((line.partition("=")[2].strip() for line in path.read_text().splitlines()
                  if line.startswith(name + "=")), "")
    if not value:
        raise ValueError("Missing " + name)
    return value


def metrics(line):
    if line.startswith("{"):
        row = json.loads(line)
        if "step" in row:
            return row
    match = re.search(r"Saved \S+ checkpoint-(\d+)", line)
    if match:
        return {"checkpoint_step": int(match[1])}
    match = re.search(r"\[([^]]+)\] (\d+)/(\d+) (images scored|images|prompts)", line)
    if match:
        return {match[1] + "/progress": int(match[2]) / int(match[3])}
    return {}


def main(args):
    import wandb
    def arg(flag, default=""):
        return args[args.index(flag)+1] if flag in args else default
    root = Path(arg("--runs")) / "flux_default"
    task, phase, shard = arg("--task"), arg("--phase"), arg("--shard")
    label = "-".join(filter(None, [task, phase, shard]))
    mode = os.getenv("WANDB_MODE", "online")
    if mode not in ("online", "offline"):
        raise ValueError("Set WANDB_MODE to online or offline")
    if mode == "online":
        os.environ["WANDB_API_KEY"] = key("WANDB_API_KEY")
    os.environ.update(WANDB_DISABLE_GIT="true", WANDB_CONSOLE="off")
    settings = dict(project=os.getenv("WANDB_PROJECT", "flowratio-flux"),
                    group=os.getenv("FLOW_GROUP", "flux-3500"), name=label,
                    job_type=phase or task, dir=str(root), save_code=False,
                    config=dict(task=task, phase=phase, shard=shard,
                                job_id=os.getenv("SLURM_JOB_ID"), effective_batch=8))
    try:
        run = wandb.init(mode=mode, **settings)
    except Exception:
        if mode != "online":
            raise
        print("W&B unavailable: switching to offline logging; sync after the job.", flush=True)
        run = wandb.init(mode="offline", **settings)
    os.environ.pop("WANDB_API_KEY", None)
    code = 1
    try:
        proc = subprocess.Popen([os.environ["FLOW_PYTHON"], "-u", "run_default.py", *args],
                                stdout=subprocess.PIPE, text=True)
        for line in proc.stdout:
            print(line, end="", flush=True)
            try:
                data = metrics(line)
                if data:
                    run.log(data)
            except Exception:
                print("W&B metric skipped; see Slurm log.", flush=True)
        code = proc.wait()
        if not code and task == "report":
            report = json.loads((root/"report.json").read_text())
            summary = json.loads(Path(report["report"]).with_suffix(".json").read_text())
            run.log({"eval": summary["mean"], "win_rate": report["win_rate"]})
        run.summary["exit_code"] = code
    finally:
        run.finish(exit_code=code)
    return code


if __name__ == "__main__":
    if sys.argv[1:] == ["--hf"]:
        if sys.stdout.isatty():
            raise SystemExit("Use setup_env.sh --download")
        print(key("HF_TOKEN"))
    else:
        raise SystemExit(main(sys.argv[1:]))
