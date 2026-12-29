import json
from pathlib import Path
import pytest
import backup


class Store:
    def __init__(self, path):
        self.path = path
        self.paths = set()
        self.revision = 0

    def get(self, name):
        return self.path / name

    def put(self, name, data):
        path = self.get(name)
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data if isinstance(data, bytes) else data.read_bytes())
        self.paths.add(name)
        self.revision += 1

    def index(self):
        return json.loads(self.get(backup.INDEX).read_bytes()) if backup.INDEX in self.paths else {}


def test_snapshot(tmp_path):
    store = Store(tmp_path / "remote")
    root = tmp_path / "run"
    folder = root / "train/flowratio/v033/checkpoint-3680"
    folder.mkdir(parents=True)
    (root / "plan.json").write_text("{}")
    (folder / "token.txt").write_text("ignored")
    (folder / "training_state.pt").write_bytes(b"state")
    (root / "keys.env").write_text("ignored")
    if backup.os.name != "nt":
        (folder.parent / "final").symlink_to(folder.name)
    rev = backup.snapshot(root, store)
    assert rev == backup.snapshot(root, store)
    with pytest.raises(FileExistsError):
        backup.restore(root, store)
    old = tmp_path / "old"
    root.rename(old)
    backup.restore(root, store)
    assert (folder / "training_state.pt").read_bytes() == b"state"
    assert not (folder / "token.txt").exists() and not (root / "keys.env").exists()
    if backup.os.name != "nt":
        assert (folder.parent / "final").samefile(folder)
    root.rename(tmp_path / "restored")
    store.get(next(p for p in store.paths if p.endswith(".tar"))).write_bytes(b"bad")
    with pytest.raises(ValueError, match="Corrupt"):
        backup.restore(root, store)
    assert not root.exists()


def test_interrupt(tmp_path, monkeypatch):
    root = tmp_path / "run"
    root.mkdir()
    plan = root / "plan.json"
    plan.write_bytes(b"old")
    store = Store(tmp_path / "remote")
    backup.snapshot(root, store)
    before = store.index()
    plan.write_bytes(b"changed")
    with pytest.raises(ValueError, match="dedicated"):
        backup.snapshot(root, store)
    plan.write_bytes(b"old")
    (root / "report.json").write_text("{}")
    def fail(*args):
        raise ConnectionError
    monkeypatch.setattr(store, "put", fail)
    with pytest.raises(ConnectionError):
        backup.snapshot(root, store)
    assert before == store.index()


def test_public_repo_denied():
    store = object.__new__(backup.PrivateStore)
    store.api = type("Fake", (), {"repo_info": lambda self: self, "private": False})()
    store.kw = {}
    with pytest.raises(PermissionError):
        store.private()


def test_wandb_publish(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from monitor import publish
    monkeypatch.setenv("FLOW_HF_REPO", "owner/private")
    (tmp_path / "report.json").write_text("{}")
    (tmp_path / "keys.env").write_text("ignored")
    added = []
    artifact = SimpleNamespace(add_file=lambda path, name: added.append(name))
    wandb = SimpleNamespace(Artifact=lambda *args, **kwargs: artifact)
    run = SimpleNamespace(summary={}, log_artifact=lambda a: SimpleNamespace(wait=lambda: added.append("done")))
    publish(tmp_path, run, wandb, "revision")
    assert added == ["report.json", "done"]
    assert run.summary["hf_revision"] == "revision"
