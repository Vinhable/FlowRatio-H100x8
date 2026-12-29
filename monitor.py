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


def publish(root, run, wandb, revision):
    artifact = wandb.Artifact("flowratio-results", type="results",
                              metadata={"hf_repo": os.environ["FLOW_HF_REPO"], "revision": revision})
    for pattern in ("report.json", "eval_full/*/summary.json", "eval_full/*/summary.md", "train/*/log.jsonl",
                    "tune_v033/lr3/train/flowratio/log.jsonl", "tune_v033/selection.json", "tune_v033/results.json", "tune_v033/screen.json",
                    "tune_v033/results.md"):
        for path in root.glob(pattern):
            if path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(root.resolve()):
                artifact.add_file(str(path), name=path.relative_to(root).as_posix())
    run.summary["hf_revision"] = revision
    run.log_artifact(artifact).wait()


def main(args):
    import wandb
    def arg(flag, default=""):
        return args[args.index(flag)+1] if flag in args else default
    root = Path(arg("--runs")) / "flux_default"
    task, phase, shard = arg("--task"), arg("--phase"), arg("--shard")
    tune = task == "tune"
    backup = task == "backup"
    label = "-".join(filter(None, [task, phase, shard]))
    mode = os.getenv("WANDB_MODE", "online")
    if backup and mode != "online":
        raise ValueError("Backup requires online W&B")
    if mode not in ("online", "offline"):
        raise ValueError("Set WANDB_MODE to online or offline")
    if mode == "online":
        os.environ["WANDB_API_KEY"] = key("WANDB_API_KEY")
    os.environ.update(WANDB_DISABLE_GIT="true", WANDB_CONSOLE="off")
    settings = dict(project=os.getenv("WANDB_PROJECT", "flowratio-flux"),
                    group=os.getenv("FLOW_GROUP", "flux-3500"), name=label,
                    job_type=phase or task, dir=os.getenv('LIVE_STATE', str(root)), save_code=False,
                    config=dict(task=task, phase=phase, shard=shard,
                                job_id=os.getenv("SLURM_JOB_ID"), effective_batch=8))
    try:
        run = wandb.init(mode=mode, **settings)
    except Exception:
        if backup or mode != "online":
            raise
        print("W&B unavailable: switching to offline logging; sync after the job.", flush=True)
        run = wandb.init(mode="offline", **settings)
    os.environ.pop("WANDB_API_KEY", None)
    code = 1
    try:
        if backup:
            publish(root, run, wandb, arg("--revision"))
            code = 0
            return code
        worker = ["run_default.py", *args]
        if tune:
            worker = ["tune_flux.py", phase, "--runs", arg("--runs")]
            if shard:
                worker += ["--shard", shard]
        proc = subprocess.Popen([os.environ["FLOW_PYTHON"], "-u", *worker],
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
        if not code and tune and phase in ("select", "report"):
            folder = root / "tune_v033"
            decision = json.loads((folder / "selection.json").read_text())
            run.log({"selected": decision["selected"], "dev_wr": decision["macro_wr"]})
            if phase == "report":
                for tag, result in json.loads((folder / "results.json").read_text()).items():
                    run.log({tag + "/macro_gain_pp": result["macro_gain_pp"],
                             tag + "/means": {m: dict(zip(result["metrics"], values))
                                              for m, values in result["means"].items()}})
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
