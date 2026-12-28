"""CPU-only FLUX LoRA scheduling and end-to-end paired selection."""
from pathlib import Path

import numpy as np
import pytest
import torch

import eval as ev
import run_default as run
import tune_flux as tune
from pv01 import flux, flux_tuning as ft
from pv01.artifacts import checkpoint_identity, read_json, write_json
from pv01.flux_lora import scheduled_lora
from pv01.protocol import PAPER_METRICS
from pv01.rewards import FakeReward
from tiny import fake_encode, tiny_flux


def test_real_flux_schedule_resets_and_is_part_of_the_cache_key(tmp_path):
    from peft import LoraConfig, get_peft_model_state_dict
    from peft.tuners.lora.layer import LoraLayer

    pipe = tiny_flux()
    model = pipe.transformer
    model.add_adapter(LoraConfig(r=4, lora_alpha=4, target_modules=flux.LORA_TARGETS, init_lora_weights=False))
    path = tmp_path / "lora"
    pipe.save_lora_weights(path, transformer_lora_layers=get_peft_model_state_dict(model))
    pipe.unload_lora_weights()
    actual = []

    def track(m, inputs):
        layer = next(x for x in m.modules() if isinstance(x, LoraLayer))
        actual.append(layer.scaling[layer.active_adapters[0]])

    def encode(ps):
        pe, po = fake_encode(ps)
        return dict(prompt_embeds=pe, pooled_prompt_embeds=po)

    model.register_forward_pre_hook(track)
    ps = tmp_path / "prompts.txt"
    ps.write_text("a cat\na dog\n")
    a = ev.parse(["--model", flux.MODEL, "--revision", flux.REVISION, "--prompts", str(ps),
                  "--methods", *([str(path)] * 3), "--names", "stock", "unity", "dynamic",
                  "--scorers", "hpsv2", "--strict", "--cfg", "3.5", "--steps", "3", "--resolution", "64",
                  "--batch", "1", "--out", str(tmp_path / "eval")])
    a.flux_lora_schedules = {"unity": [1.] * 3, "dynamic": [4., 2., 1.5]}
    ev.generate_and_score(a, pipe=pipe, device="cpu", encode_fn=encode, scorers={"hpsv2": FakeReward()})
    assert actual == [1.] * 12 + [4., 2., 1.5] * 2
    root = Path(ev.proto_dir(a))
    for i in range(2):
        raw = ev.image_path(root / "stock", i, 0).read_bytes()
        assert raw == ev.image_path(root / "unity", i, 0).read_bytes()
        assert raw != ev.image_path(root / "dynamic", i, 0).read_bytes()
    with pytest.raises(RuntimeError, match="interrupt"):
        with scheduled_lora(pipe, [3.] * 3):
            raise RuntimeError("interrupt")
    track(model, ())
    assert actual[-1] == 1.
    ev.read_scores(a)
    a.flux_lora_schedules["dynamic"][0] = 2.
    with pytest.raises(ValueError, match="checkpoint differs"):
        ev.summarize(a)
    with pytest.raises(ValueError, match="evaluation inputs changed"):
        ev.generate_and_score(a, pipe=pipe, device="cpu")
    a.flux_lora_schedules["dynamic"][1] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        ev.render_identity(a, "dynamic", str(path))


def test_split_excludes_train_and_validation():
    ids = tune.dev_indices()
    all_dev = ids["screen"] + ids["confirm"]
    original = sorted((i for i in range(run.N) if run.is_val(i, run.HOLDOUT)),
                      key=lambda i: (i % run.SHARDS, i))
    assert len(ids["screen"]) == 96 and len(ids["confirm"]) == 154
    assert len(set(all_dev)) == 250 and set(all_dev) == set(original[32:])
    assert ids == tune.dev_indices()


def test_no_advancement_on_ties_or_metric_collapse():
    scores = {m: np.zeros((154, 5)) for m in (ft.STOCK, "fr")}
    assert ft.confirm(scores, "fr")["selected"] == ft.STOCK
    scores["fr"][:] = 1
    scores["fr"][:, 3] = -1
    choice = ft.confirm(scores, "fr")
    assert choice["macro_wr"] > 50 and not choice["checks"]["metric_guard"]
    assert choice["selected"] == ft.STOCK
    scores["fr"][:] = 1
    scores["sft"] = np.ones((154, 5)) * 2
    with pytest.raises(ValueError, match="FlowRatio"):
        ft.screen(scores)
    del scores["sft"]
    scores["fr"][76:] = -1
    assert not ft.confirm(scores, "fr")["checks"]["positive_lower_bound"]


def fake_run(out, monkeypatch, *, train=False):
    # Use a real default plan and frozen prompt files. Avoid symlink privileges on Windows.
    out.mkdir()
    original = run.final_path
    monkeypatch.setattr(run, "final_path", lambda d, m: original(d, m).parent / f"checkpoint-{tune.END}")
    _, prompts, tests = run.freeze_inputs(out)
    write_json(out / "plan.json", run.plan("flux", out, prompts, tests))
    for m in run.METHODS:
        paths = [run.final_path(out, m)]
        if m == ft.STOCK:
            paths.append(paths[0].parent / f"checkpoint-{tune.EPOCH}")
        for p in paths:
            p.mkdir(parents=True)
            (p / "pytorch_lora_weights.safetensors").write_bytes(b"fake")
        write_json(out / "train" / m / "completed.json", dict(checkpoints=[checkpoint_identity(p) for p in paths]))
    return tune.prepare(out, train=train)


def test_opt_in_lr_trial_reuses_pairs_and_trains_only_flowratio(tmp_path, monkeypatch):
    out = tmp_path / "flux_default"
    extra = out / tune.FOLDER / "lr3"
    calls = []

    def train_only_fr(target, recipe, name):
        assert target == extra and name == ft.STOCK
        assert list(recipe["train"]) == [ft.STOCK]
        args = recipe["train"][name]
        original = read_json(out / "plan.json")["train"][name]
        assert [(a, b) for a, b in zip(original, args) if a != b] == [
            (str(out / "train" / name), str(extra / "train" / name)),
            ("2e-6", "3e-6"), ("4e-7", "6e-7")]
        parsed = run.train.parse(args)
        assert parsed.methods == "v033" and parsed.pair_cfg == 3.5
        paths = [run.final_path(target, name).parent / f"checkpoint-{step}" for step in (1840, 3680)]
        for p in paths:
            p.mkdir(parents=True)
            (p / "pytorch_lora_weights.safetensors").write_bytes(b"trial")
        write_json(target / "train" / name / "completed.json", dict(checkpoints=[checkpoint_identity(p) for p in paths]))
        calls.append(name)

    monkeypatch.setattr(torch.cuda, "device_count", run.flow_gpus)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(run, "verified_pairs", lambda *args: run.N)
    monkeypatch.setattr(run, "check_assets", lambda *args, **kwargs: None)
    monkeypatch.setattr(run, "train_method", train_only_fr)
    tests = fake_run(out, monkeypatch, train=True)
    tune.prepare(out)
    assert calls == [ft.STOCK]
    assert set(read_json(out / tune.FOLDER / "design.json")["grid"]) == set(tune.ALL_GRID)
    args = tune.arguments(out, tests, "screen", [ft.STOCK, "fr_lr3"])
    assert Path(args.methods[1]).is_relative_to(extra)
    assert not Path(args.methods[0]).is_relative_to(extra)
    assert (args.seeds, args.steps, args.cfg) == ([101], 50, 3.5)


def fake_render(a, *, improve=True):
    root = Path(ev.proto_dir(a))
    root.mkdir(parents=True, exist_ok=True)
    items = ev.load_eval_prompts(a)
    write_json(root / "protocol.json", ev.protocol_identity(a, items))
    for spec, name in zip(a.methods, a.names):
        directory = root / name
        directory.mkdir(exist_ok=True)
        write_json(directory / "checkpoint.json", ev.render_identity(a, name, spec))
        for shard in range(a.num_shards):
            rows = {}
            for i, s in ev.shard_jobs(a, items, shard):
                score = float(name == "fr_middle" and improve)
                if name == "fr_middle" and s == 0 and items[i][0].startswith("opdv1"):
                    score = -1.
                rows[i, s] = dict(i=i, s=s, set=items[i][0], **dict.fromkeys(PAPER_METRICS, score))
            ev.write_score_rows(directory / f"scores.shard{shard}.jsonl", rows)


@pytest.mark.parametrize("passes", [False, True])
def test_pipeline_with_original_prompts(tmp_path, monkeypatch, passes):
    out = tmp_path / "flux_default"
    tests = fake_run(out, monkeypatch)
    root = out / tune.FOLDER
    monkeypatch.setattr(ft, "BOOTSTRAPS", 100)
    def render_flowratio_only(a):
        assert not set(a.names).intersection(ft.OPPONENTS)
        assert all(Path(p).parent == run.final_path(out, ft.STOCK).parent for p in a.methods)
        fake_render(a, improve=passes or a.seeds == [101])

    monkeypatch.setattr(tune, "render", render_flowratio_only)
    with pytest.raises(ValueError, match="Only FlowRatio"):
        tune.arguments(out, tests, "screen", ["sft"])
    for task in ("plan", "screen", "confirm", "select"):
        tune.execute(out, tests, task, 0)
    # No reference scores existed until after selection.
    choice = read_json(root / "selection.json")
    assert choice["candidate"] == "fr_middle"
    assert choice["selected"] == ("fr_middle" if passes else ft.STOCK)
    assert choice["deployment"]["scales"] == (tune.schedule("fr_middle") if passes else [1.] * 50)
    assert Path(choice["deployment"]["checkpoint"]).is_dir()
    original = tune.arguments(out, tests, "original", ft.CONTROLS)
    fake_render(original)
    tune.execute(out, tests, "test", 0)
    assert (root / "test").exists() == passes
    tune.execute(out, tests, "report", 0)
    data = read_json(root / "results.json")
    hpd, opd = data["hpdv2_1500"], data["opdv1_2000"]
    assert (hpd["n"], opd["n"]) == (1500, 2000)
    assert hpd["macro_gain_pp"] == (50 if passes else 0)
    assert opd["macro_gain_pp"] == (-50 if passes else 0)
    assert "pnapo" in (root / "results.md").read_text(encoding="utf-8")
    assert not (Path(ev.proto_dir(original)) / "fr_middle").exists()
    assert set(read_json(root / "reference_scores.json")) == set(ft.CONTROLS)
    score_path = Path(ev.proto_dir(original)) / "dpo" / "scores.shard0.jsonl"
    original_rows = score_path.read_bytes()
    score_path.write_bytes(original_rows.replace(b'"pickscore": 0.0', b'"pickscore": 1.0', 1))
    with pytest.raises(ValueError, match="evaluation inputs changed"):
        tune.execute(out, tests, "report", 0)
    score_path.write_bytes(original_rows)
    (Path(ev.proto_dir(original)) / "sft" / "scores.shard3.jsonl").unlink()
    with pytest.raises(ValueError, match="complete scores"):
        tune.execute(out, tests, "report", 0)
    (run.final_path(out, ft.STOCK) / "pytorch_lora_weights.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint"):
        tune.prepare(out)
