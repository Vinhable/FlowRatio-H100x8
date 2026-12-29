"""Replay flushed LR3 training records into a separate resumable W&B run."""
import json
import os
from pathlib import Path
import sys
import time

from monitor import key


def rows(path, start):
    if not path.is_file():
        return
    with path.open("rb") as stream:
        for index, line in enumerate(stream):
            if index < start:
                continue
            if not line.endswith(b"\n"):
                break
            yield index, json.loads(line)


def main(root, state):
    import wandb
    os.environ.update(WANDB_API_KEY=key("WANDB_API_KEY"), WANDB_DISABLE_GIT="true", WANDB_CONSOLE="off")
    identity = state / "wandb-id"
    if not identity.exists():
        identity.write_text(wandb.util.generate_id())
    run = wandb.init(project=os.getenv("WANDB_PROJECT", "flowratio-flux"),
                     name="lr3-live-backup", id=identity.read_text().strip(),
                     resume="allow", mode="online", dir=str(state), save_code=False)
    folder = root / "tune_v033"
    log = folder / "lr3/train/flowratio/log.jsonl"
    cursor = run.step
    try:
        while True:
            for i, row in rows(log, cursor):
                run.log(row, step=i, commit=True)
                cursor = i + 1
            print(f"W&B {run.url}: {cursor} log records", flush=True)
            if (folder / "results.md").is_file() and (folder / "results.json").is_file():
                break
            time.sleep(60)
    finally:
        run.finish()


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
