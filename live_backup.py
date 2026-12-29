"""Read-only sidecar for an existing Slurm run. No training imports."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time

import backup

LIVE = "flowratio/live.json"
TRIAL = "tune_v033/lr3/train/flowratio/"
LOG = TRIAL + "log.jsonl"


def groups(files):
    # Separate growing score tables from immutable images. Bundle checkpoint
    # weights and training state in the same commit.
    buckets = {}
    for name, meta in files.items():
        p = Path(name)
        if p.parent.name.startswith("checkpoint-"):
            label = "checkpoint"
        elif p.suffix in {".png", ".jpg", ".npy"}:
            label = "bulk"
        else:
            label = "metadata"
        buckets.setdefault((p.parent, label), {})[name] = meta
    for (folder, label), group in buckets.items():
        if label == "checkpoint":
            if {"pytorch_lora_weights.safetensors", "training_state.pt"} <= {Path(n).name for n in group}:
                yield group
        else:
            yield from backup.chunks(group)


def priority(group):
    name = next(iter(group))
    p = Path(name)
    if p.parent.name.startswith("checkpoint-"):
        return (0 if name.startswith(TRIAL) else 2, -int(p.parent.name.split("-")[-1]))
    return (3 if p.suffix in {".png", ".jpg", ".npy"} else 1, 0)


def pack(root, group, archive):
    with tarfile.open(archive, "w") as tar:
        for name, (size, ns) in group.items():
            path = root / name
            if path.is_symlink() or not path.resolve().is_relative_to(root):
                raise ValueError("Invalid source path")
            with path.open("rb") as stream:
                before = os.fstat(stream.fileno())
                if (before.st_size, before.st_mtime_ns) != (size, ns):
                    return False
                if name.endswith("log.jsonl") and size:
                    stream.seek(-1, 2)
                    if stream.read(1) != b"\n":
                        return False
                    stream.seek(0)
                info = tar.gettarinfo(arcname=name, fileobj=stream)
                if not info.isfile():
                    raise ValueError(name)
                tar.addfile(info, stream)
                after = path.stat()
                if (after.st_size, after.st_mtime_ns) != (size, ns):
                    return False
    return True


def sync(root, store, *, final=False, budget=300):
    plan = backup.digest(root / "plan.json")
    previous = json.loads(store.get(LIVE).read_bytes()) if LIVE in store.paths else {}
    for index in (previous, store.index()):
        if index and (index["root"] != str(root) or index.get("plan") != plan):
            raise ValueError("Backup destination belongs to another experiment")
    files, links = backup.inventory(root, live=True)
    entries = {k: v for k, v in previous.get("chunks", {}).items() if v["archive"] in store.paths}
    known = {n: meta for entry in entries.values() if entry["archive"] in store.paths
             for n, meta in entry["files"].items()}
    missing = set(known) - files.keys()
    for name in missing:
        folder = Path(name).parent.name
        if not folder.startswith("checkpoint-"):
            raise RuntimeError("Previously saved outputs disappeared; preserving last revision")
    changed = {n: meta for n, meta in files.items() if known.get(n) != meta}
    # If one checkpoint member changes, capture its complete directory again.
    touched = {Path(n).parent for n in changed if Path(n).parent.name.startswith("checkpoint-")}
    if touched:
        changed.update((n, m) for n, m in files.items() if Path(n).parent in touched)
    deadline = time.monotonic() + budget
    pending = False
    for group in sorted(groups(changed), key=priority):
        with tempfile.TemporaryDirectory() as tmp:
            part = Path(tmp) / "live.tar"
            try:
                if not pack(root, group, part):
                    pending = True
                    continue
            except FileNotFoundError:
                pending = True
                continue
            key = backup.digest(part)
            remote = f"flowratio/parts/{key}.tar"
            if remote not in store.paths:
                store.put(remote, part)
            entries.pop(key, None)
            entries[key] = dict(archive=remote, files=group)
            if not final and time.monotonic() >= deadline:
                pending = True
                break
    # An updated file invalidates only its own membership in an older tar.
    # Restore filters each archive by the remaining membership.
    winners = {}
    for tag, entry in entries.items():
        for name in entry["files"]:
            winners[name] = tag
    clean = {}
    for tag, entry in entries.items():
        keep = {n: m for n, m in entry["files"].items() if winners[n] == tag and n in files}
        if keep:
            clean[tag] = dict(archive=entry["archive"], files=keep)
    captured = {n: m for entry in clean.values() for n, m in entry["files"].items()}
    links = {n: t for n, t in links.items()
             if (Path(n).parent / t / "training_state.pt").as_posix() in captured}
    complete = not pending and captured == files
    if final and (not complete or backup.inventory(root) != (files, links)):
        raise RuntimeError("Run still changing or incomplete; cannot finalize")
    manifest = dict(root=str(root), plan=plan, links=links, chunks=clean,
                    status="full" if final else "live")
    if manifest != previous:
        store.put(LIVE, json.dumps(manifest, sort_keys=True).encode())
    if final and store.index() != manifest:
        store.put(backup.INDEX, json.dumps(manifest, sort_keys=True).encode())
    print(f"HF revision={store.revision} files={len(captured)}/{len(files)} final={final}", flush=True)
    return complete


def main():
    from filelock import FileLock
    os.umask(0o077)
    root = Path(os.environ["WORK"]).resolve() / "runs/flux_default"
    state = Path(os.environ["LIVE_STATE"]).resolve()
    if state.is_relative_to(root):
        raise ValueError("Keep LIVE_STATE outside the run")
    state.mkdir(parents=True, exist_ok=True)
    os.environ.pop("FLOW_REVISION", None)
    monitor = os.environ["CONDA_PREFIX"] + "/monitor/bin/python"
    with FileLock(str(state / "watch.lock"), timeout=0):
        proc = None
        published = False
        try:
            while True:
                if proc is None or (proc.poll() is not None and proc.returncode != 0):
                    proc = subprocess.Popen([monitor, "-u", "live_metrics.py", str(root), str(state)])
                try:
                    store = backup.PrivateStore(False)
                    final = (root / "tune_v033/results.md").is_file() and (root / "tune_v033/results.json").is_file()
                    if final:
                        time.sleep(15)
                    complete = sync(root, store, final=final)
                    if final or not published:
                        subprocess.run([monitor, "monitor.py", "--task", "backup", "--runs",
                                        str(root.parent), "--revision", store.revision], check=True, cwd=Path.cwd())
                        published = True
                    if final:
                        if proc.wait(timeout=120) != 0:
                            raise RuntimeError("W&B history sync failed")
                        print("FINAL BACKUP COMPLETE", flush=True)
                        return
                except Exception as exc:
                    print("Backup retry:", type(exc).__name__, "check storage, credentials and connectivity", flush=True)
                    complete = True
                time.sleep(120 if complete else 5)
        finally:
            if proc and proc.poll() is None:
                proc.terminate()


if __name__ == "__main__":
    main()
