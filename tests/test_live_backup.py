import pytest
import backup
import live_backup as live
from live_metrics import rows
from test_backup import Store


def test_active_run(tmp_path, monkeypatch):
    store = Store(tmp_path / "remote")
    root = tmp_path / "run"
    log = root / live.LOG
    log.parent.mkdir(parents=True)
    (root / "plan.json").write_text("{}")
    log.write_bytes(b'{"step":10}\n{"step":')
    assert list(rows(log, 0)) == [(0, {"step": 10})]
    assert not live.sync(root, store)
    assert backup.INDEX not in store.paths
    log.write_bytes(b'{"step":10}\n{"step":20}\n')
    assert list(rows(log, 1)) == [(1, {"step": 20})]
    args = log.parent / "args.json"
    args.write_bytes(b"{}")
    assert live.sync(root, store)
    rev = store.revision
    assert live.sync(root, store)
    assert store.revision == rev
    ckpt = log.parent / "v033/checkpoint-250"
    ckpt.mkdir(parents=True)
    (ckpt / "training_state.pt").write_bytes(b"state")
    assert not live.sync(root, store)
    (ckpt / "pytorch_lora_weights.safetensors").write_bytes(b"weights")
    with log.open("ab") as f:
        f.write(b'{"step":30}\n')
    assert live.sync(root, store, final=True)
    monkeypatch.setattr(backup, "INDEX", live.LIVE)
    root.rename(tmp_path / "original")
    backup.restore(root, store)
    assert args.read_bytes() == b"{}"
    assert len(list(rows(log, 0))) == 3
    assert (ckpt / "training_state.pt").read_bytes() == b"state"


def test_changed_during_archive(tmp_path):
    path = tmp_path / "log.jsonl"
    path.write_bytes(b"{}\n")
    meta = [path.stat().st_size, path.stat().st_mtime_ns]
    path.write_bytes(b"{}\n{}\n")
    assert not live.pack(tmp_path, {"log.jsonl": meta}, tmp_path / "part.tar")


def test_cleanup_preserves_revision(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    (root / "plan.json").write_text("{}")
    report = root / "report.json"
    report.write_bytes(b"{}")
    store = Store(tmp_path / "remote")
    assert live.sync(root, store)
    rev = store.revision
    report.unlink()
    with pytest.raises(RuntimeError, match="disappeared"):
        live.sync(root, store)
    assert store.revision == rev
