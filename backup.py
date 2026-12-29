"""Private, versioned snapshots of a quiescent FLUX experiment."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tarfile
import tempfile

from monitor import key

LIMIT = 2 * 1024**3
INDEX = "flowratio/index.json"
TOP = {"train", "pairs", "eval_full", "tune_v033"}
ROOT_FILES = {"plan.json", "report.json", "train_prompts.jsonl"}
EXT = {".json", ".jsonl", ".png", ".jpg", ".npy", ".safetensors", ".pt", ".md", ".csv", ".txt"}


def allowed(rel):
    return (not rel.is_absolute() and ".." not in rel.parts and
            not any(p.startswith(".") or p in {"wandb", "locks", "keys", "secrets"}
                    for p in rel.parts) and
            (rel.name in ROOT_FILES if len(rel.parts) == 1 else
             rel.parts[0] in TOP and rel.suffix in EXT and
             not re.search(r"token|secret|password|credential|api_key|keys\.", rel.name, re.I)))


def inventory(root, *, live=False):
    files, links = {}, {}
    for base, dirs, names in os.walk(root, onerror=raise_error):
        folder = Path(base)
        for name in sorted(dirs + names):
            path = folder / name
            rel = path.relative_to(root)
            if path.is_symlink():
                if name == "final" and rel.parts[0] in TOP:
                    target = os.readlink(path)
                    if not re.fullmatch(r"checkpoint-\d+", target) or not path.is_dir():
                        raise ValueError(f"Invalid final adapter: {rel}")
                    links[rel.as_posix()] = target
                elif allowed(rel):
                    raise ValueError(f"Unexpected symlink: {rel}")
            elif name in names and allowed(rel):
                try:
                    stat = path.stat()
                except FileNotFoundError:
                    if live:
                        continue
                    raise
                files[rel.as_posix()] = [stat.st_size, stat.st_mtime_ns]
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in {"wandb", "locks"}
                         and (folder != root or d in TOP))
    if "plan.json" not in files:
        raise ValueError("Missing original plan")
    return files, links


def raise_error(error):
    raise error


def chunks(files):
    group, size, parent = {}, 0, None
    for name, meta in sorted(files.items()):
        directory = Path(name).parent
        if group and (directory != parent or size + meta[0] > LIMIT):
            yield group
            group, size = {}, 0
        group[name] = meta
        size += meta[0]
        parent = directory
    if group:
        yield group


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def snapshot(root, store):
    files, links = inventory(root)
    previous = store.index()
    if previous and (previous["root"] != str(root) or previous.get("plan") != digest(root / "plan.json")):
        raise ValueError("Use a dedicated backup repo for this WORK")
    result = dict(root=str(root), plan=digest(root / "plan.json"), links=links, chunks={})
    for group in chunks(files):
        tag = hashlib.sha256(json.dumps(group, sort_keys=True).encode()).hexdigest()
        entry = previous.get("chunks", {}).get(tag)
        if not entry or entry["archive"] not in store.paths or any(
                Path(name).suffix in {".json", ".jsonl", ".md", ".csv", ".txt"} for name in group):
            with tempfile.TemporaryDirectory() as tmp:
                archive = Path(tmp) / "part.tar"
                with tarfile.open(archive, "w") as tar:
                    for name in group:
                        tar.add(root / name, arcname=name, recursive=False)
                remote = "flowratio/parts/" + digest(archive) + ".tar"
                if remote not in store.paths:
                    store.put(remote, archive)
                entry = dict(archive=remote, files=group)
        result["chunks"][tag] = entry
    if inventory(root) != (files, links):
        raise RuntimeError("Run changed during backup; wait for writers to stop and retry")
    if previous != result:
        store.put(INDEX, json.dumps(result, sort_keys=True).encode())
    print(f"HF snapshot: {store.revision}, {len(files)} files", flush=True)
    return store.revision


def restore(root, store):
    manifest = store.index()
    if not manifest or manifest["root"] != str(root):
        raise ValueError("Restore to the original absolute path")
    if root.exists() or root.is_symlink():
        raise FileExistsError(f"Refusing to overwrite {root}")
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / "restored"
        stage.mkdir()
        print("Restoring", manifest.get("status", "full"), flush=True)
        for part in manifest["chunks"].values():
            archive = store.get(part["archive"])
            if part["archive"] != "flowratio/parts/" + digest(archive) + ".tar":
                raise ValueError("Corrupt backup archive")
            expected = dict(part["files"])
            with tarfile.open(archive) as tar:
                for member in tar:
                    name = member.name
                    if not member.isfile() or not allowed(Path(name)):
                        raise ValueError(f"Unsafe archive entry: {name}")
                    # Incremental archives may contain superseded files.
                    if name not in expected and manifest.get("status") in {"live", "full"}:
                        continue
                    size, ns = expected.pop(name)
                    if size != member.size:
                        raise ValueError(name)
                    path = stage / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with tar.extractfile(member) as src, path.open("xb") as dest:
                        shutil.copyfileobj(src, dest)
                    os.utime(path, ns=(ns, ns))
            if expected:
                raise ValueError("Incomplete backup")
        for name, target in manifest["links"].items():
            rel = Path(name)
            if (rel.is_absolute() or ".." in rel.parts or rel.name != "final"
                    or not re.fullmatch(r"checkpoint-\d+", target)):
                raise ValueError("Unsafe adapter link")
            (stage / rel).symlink_to(target, target_is_directory=True)
        inventory(stage)
        stage.rename(root)


class PrivateStore:
    def __init__(self, saving):
        from huggingface_hub import HfApi
        self.api = HfApi(token=key("HF_TOKEN"), endpoint="https://huggingface.co")
        repo = os.environ["FLOW_HF_REPO"]
        if repo.count("/") != 1:
            raise ValueError("Set FLOW_HF_REPO=owner/dedicated-dataset")
        self.kw = dict(repo_id=repo, repo_type="dataset")
        if saving:
            self.api.create_repo(**self.kw, private=True, exist_ok=True)
        info = self.private()
        self.revision = info.sha if saving else os.getenv("FLOW_REVISION") or info.sha
        self.paths = set(self.api.list_repo_files(**self.kw, revision=self.revision))

    def private(self):
        info = self.api.repo_info(**self.kw)
        if info.private is not True:
            raise PermissionError("Refusing non-private HF dataset")
        return info

    def get(self, name):
        return Path(self.api.hf_hub_download(**self.kw, filename=name, revision=self.revision))

    def index(self):
        return json.loads(self.get(INDEX).read_bytes()) if INDEX in self.paths else {}

    def put(self, name, data):
        self.private()
        commit = self.api.upload_file(**self.kw, path_or_fileobj=data, path_in_repo=name,
                                      parent_commit=self.revision, commit_message="FlowRatio: " + name)
        self.revision = commit.oid
        self.paths.add(name)


if __name__ == "__main__":
    if sys.argv[1:] not in (["save"], ["restore"]):
        raise SystemExit("Usage: python backup.py save|restore")
    os.umask(0o077)
    folder = Path(os.environ["WORK"]).resolve() / "runs/flux_default"
    save = sys.argv[1] == "save"
    if not save and os.getenv("FLOW_RESTORE_LIVE") == "1":
        INDEX = "flowratio/live.json"
    revision = (snapshot if save else restore)(folder, PrivateStore(save))
    if save:
        import subprocess
        subprocess.run([os.environ["CONDA_PREFIX"] + "/monitor/bin/python", "monitor.py",
                        "--task", "backup", "--runs", str(folder.parent), "--revision", revision], check=True)
