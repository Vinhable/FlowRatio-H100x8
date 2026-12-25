"""FLUX package: model-card sampler plan, pairs, SFT/DPO/PNAPO/FlowRatio LoRAs, resume, OOM fallback, report."""
from collections import Counter
import json
from pathlib import Path
import subprocess

import pytest
import torch
from safetensors.torch import load_file

import eval as ev
import gen_pairs
import report_ci as ci
import run_default as run
import train
from pv01 import flux, v031
from pv01.rewards import FakeReward
from tiny import FLUX_CFG, fake_encode, tiny_flux


def test_plan_uses_model_card_sampler(tmp_path, monkeypatch):
    name = "flux"
    monkeypatch.setattr(run, "check_assets", lambda *args, **kwargs: None)
    for task in ("pairs", "report"):
        run.main(["--model", name, "--task", task, "--runs", str(tmp_path), "--prepare-only"])
    out = tmp_path / f"{name}_default"
    config = json.loads((out / "plan.json").read_text())
    spec = run.MODELS[name]
    # FLUX.1-dev model card: guidance 3.5, 50 steps, 1024 px, T5 512, for the pairs and for evaluation.
    expected = (3.5, 50, 1024, 512)
    pairs = gen_pairs.parse(config["generate"])
    assert (pairs.cfg, pairs.steps, pairs.resolution, pairs.max_sequence_length) == expected
    assert (pairs.model, pairs.n_prompts, pairs.k, pairs.save_png_first) == (spec["model"], 15000, 2, 15000)
    assert (pairs.batch_images, pairs.text_batch, pairs.vae_batch) == tuple(spec["generation"].values())
    updates = 1840
    assert (config["train_pairs"], config["updates_per_epoch"], config["updates"]) == (14718, updates, 2 * updates)
    for method, flag in run.FLAGS.items():
        args = train.parse(config["train"][method])
        assert (args.methods, args.max_epochs, args.beta) == (flag, 2, spec["beta"])
        assert args.pair_cfg == pairs.cfg             # training feeds the pairs' guidance to the embedding
        assert (args.resume_every, args.keep_every) == (50, 250)
        assert args.keep_every % args.resume_every == 0
        assert (args.n_t == 4) == (method == "flowratio")
        assert args.gradient_checkpointing == (method != "sft")
        assert args.batch_pairs == (1 if method == "sft" else 2)
        assert pairs.num_shards == 8
        assert (str(args.lr), str(args.min_lr)) == tuple(map(str, map(float, spec["lr"][method])))
        # Baselines: PNAPO paper (constant 1e-6, n1 = 1000, n2 = 2000). FlowRatio: original run_flux_v033.py.
        assert (args.lr, args.min_lr) == ((2e-6, 4e-7) if method == "flowratio" else (1e-6, 1e-6))
        assert (args.warmup, args.rank, args.batch_pairs * args.grad_accum * (4 if method == "flowratio" else 1), args.t_mode) == (500, 32, 8, "uniform")
        rate = [v031.learning_rate(s, args.lr, args.warmup, updates, 2 * updates, args.min_lr) for s in (500, 1840, 3680)]
        assert rate == pytest.approx([args.lr, args.lr, args.min_lr])
        assert method != "pnapo" or (args.n1, args.n2) == (1000, 2000)
        assert method != "flowratio" or (args.winner_cap, args.winner_decay) == (0.15, 0.9)
        cfg = ev.parse(config["evaluate"][method])
        assert (cfg.cfg, cfg.steps, cfg.resolution, cfg.max_sequence_length) == expected
        assert cfg.num_shards == 8
        assert cfg.precision == spec["eval_precision"] and cfg.no_summary
        assert (cfg.batch, cfg.score_batch) == (spec["eval_batch"], spec["score_batch"])
        assert cfg.methods == [str(run.final_path(out, method))]
    base = ev.parse(config["evaluate"]["base"])
    items = ev.load_eval_prompts(base)
    assert Counter(tag for tag, _ in items) == {"hpdv2_1500": 1500, "opdv1_2000": 2000} and base.methods == ["base"]
    assert run.TEST == len(items) == 3500
    # A frozen prompt file that no longer matches the package stops every task.
    frozen = out / run.EVAL_DIR / "hpdv2_1500.jsonl"
    frozen.write_bytes(frozen.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Unexpected prompt file"):
        run.main(["--model", name, "--task", "report", "--runs", str(tmp_path), "--prepare-only"])
    assert not (out / "pairs").exists()


def make_pairs(tmp_path, cfg, pipe):
    prompts = tmp_path / "train.txt"
    prompts.write_text("".join(f"A drawing of object {i}\n" for i in range(20)))
    common = ["--model", flux.MODEL, "--revision", flux.REVISION]
    args = gen_pairs.parse(common + ["--prompts", str(prompts), "--steps", "2", "--resolution", "64",
                                     "--cfg", str(cfg), "--out", str(tmp_path / "pairs"), "--batch_images", "4"])
    data = gen_pairs.run(args, pipe=pipe, device="cpu", encode_fn=fake_encode, scorers={"hpsv2": FakeReward()})
    info = json.loads((Path(data) / "info.json").read_text())
    assert info["cfg"] == cfg
    # FLUX guidance is an embedding: no empty-prompt branch is stored at any guidance.
    assert not (Path(data) / "null_prompt_embeds.npy").exists()
    return common, data


def test_sharded_pairs_are_audited_and_trained_together(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(run, "SHARDS", 2)
    texts = [f"A drawing of object {i}" for i in range(20)]
    prompts = tmp_path / "train.txt"
    prompts.write_text("\n".join(texts))
    common = ["--model", flux.MODEL, "--revision", flux.REVISION]
    config = {"generate": common + ["--prompts", str(prompts), "--steps", "2", "--resolution", "64", "--cfg", "3.5",
                                    "--num_shards", "2", "--out", str(tmp_path / "pairs"), "--batch_images", "4"]}
    for shard in range(2):
        with pytest.raises(FileNotFoundError):         # methods refuse to start on a partial set
            run.verified_pairs(tmp_path, config, texts, range(2))
        args = gen_pairs.parse([*config["generate"], "--shard", str(shard)])
        gen_pairs.run(args, pipe=tiny_flux().to(dtype=torch.bfloat16), device="cpu", encode_fn=fake_encode,
                      scorers={"hpsv2": FakeReward()})
        assert run.verified_pairs(tmp_path, config, texts, [shard]) == 10
    assert run.verified_pairs(tmp_path, config, texts, range(2)) == 20
    cfg_path = tmp_path / "tiny.json"
    cfg_path.write_text(json.dumps(FLUX_CFG))
    out = tmp_path / "train" / "sft"
    train.main(train_args(common, str(tmp_path / "pairs" / "shard_*"), out, "sft", cfg_path, 3.5))
    meta = json.loads((out / "args.json").read_text())
    assert meta["n_train"] + meta["n_val"] >= 18 and meta["n_train"] > 10


def train_args(common, data, out, method, cfg_path, pair_cfg, checkpointing=True):
    return common + ["--gradient_checkpointing"] * checkpointing + ["--data", data, "--out", str(out), "--methods", method, "--transformer_config", str(cfg_path),
                     "--max_epochs", "2", "--batch_pairs", "1", "--grad_accum", "4", "--rank", "4",
                     "--lora_alpha", "4", "--lr", "1e-3", "--min_lr", "1e-4", "--warmup", "1", "--save_each_epoch",
                     "--resume", "--resume_every", "2", "--keep_every", "4", "--pair_cfg", str(pair_cfg),
                     "--beta", "50", "--n_t", "4" if method == "v033" else "1", "--t_mode", "uniform",
                     "--num_workers", "0", "--wt_pairs", "2", "--wt_bins", "2", "--val_pairs", "2",
                     "--val_every", "100", "--log_every", "1", "--val_permille", "150"]


def interrupted_then_resumed(args, out, method, monkeypatch, stop_at, resume_args=None):
    """Fail right after a mid-epoch save, then rerun the same command (or resume_args)."""
    original = v031.save_checkpoint

    def preempt(root, *a, **k):
        original(root, *a, **k)
        if a[3] == stop_at:          # (save_adapter, optimizer, control, step, ...)
            raise KeyboardInterrupt("simulated preemption")

    monkeypatch.setattr(v031, "save_checkpoint", preempt)
    with pytest.raises(KeyboardInterrupt):
        train.main(args)
    assert (out / method / f"checkpoint-{stop_at}").is_dir() and not (out / method / "final").exists()
    monkeypatch.setattr(v031, "save_checkpoint", original)
    train.main(resume_args or args)


@pytest.mark.parametrize("cfg", [1.0, 3.5])
def test_pairs_train_and_resume(tmp_path, monkeypatch, cfg):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    common, data = make_pairs(tmp_path, cfg, tiny_flux())
    cfg_path = tmp_path / "tiny.json"
    cfg_path.write_text(json.dumps(FLUX_CFG))
    methods = ("sft", "dpo", "pnapo", "v033")
    finals = {}
    for method in methods:
        out = tmp_path / "train" / method
        args = train_args(common, data, out, method, cfg_path, cfg)
        train.main(args)
        meta = json.loads((out / "args.json").read_text())
        updates = meta["hold_steps"]
        assert meta.get("pair_cfg", 1.0) == cfg and meta["max_steps"] == 2 * updates
        # Resume-only checkpoints are pruned. Epoch ends and multiples of --keep_every stay.
        kept = sorted(int(p.name.split("-")[1]) for p in (out / method).glob("checkpoint-*"))
        assert kept == sorted({*range(4, 2 * updates, 4), updates, 2 * updates})
        weights = load_file(str(out / method / "final" / "pytorch_lora_weights.safetensors"))
        assert any(w.count_nonzero() for k, w in weights.items() if "lora_B" in k)
        finals[method] = weights
        logs = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
        assert all(m["loss"] == m["loss"] for r in logs for k, m in r.items() if k == method)

        # Preempt in the second epoch at a mid-epoch save, resume and land on identical weights. The first part
        # runs without gradient checkpointing and the resume uses it, as after an out-of-memory retry.
        again = tmp_path / "again" / method
        stop_at = next(s for s in range(updates + 1, 2 * updates) if s % 2 == 0)
        interrupted_then_resumed(train_args(common, data, again, method, cfg_path, cfg, checkpointing=False), again,
                                 method, monkeypatch, stop_at, train_args(common, data, again, method, cfg_path, cfg))
        resumed = load_file(str(again / method / "final" / "pytorch_lora_weights.safetensors"))
        assert weights.keys() == resumed.keys()
        assert all(torch.equal(weights[k], resumed[k]) for k in weights), method
    # Different objectives give different adapters from the same initialization.
    keys = sorted(finals["sft"])
    for a, b in (("sft", "dpo"), ("dpo", "pnapo"), ("pnapo", "v033")):
        assert any(not torch.equal(finals[a][k], finals[b][k]) for k in keys)

    wrong = 7.0 if cfg == 1 else 1.0
    with pytest.raises(ValueError, match=f"expected CFG {wrong:g}"):
        bad = tmp_path / "train" / "wrong_cfg"
        args = train_args(common, data, bad, "sft", cfg_path, wrong)
        train.main(args)


def test_flux_guidance_reaches_the_embedding():
    pipe = tiny_flux()
    x = torch.randn(1, 16, 8, 8)
    pe, po = fake_encode(["a"])
    with torch.no_grad():
        low = flux.velocity(pipe.transformer, x, torch.full((1,), .5), pe, po, x.dtype, guidance=1.0)
        high = flux.velocity(pipe.transformer, x, torch.full((1,), .5), pe, po, x.dtype, guidance=3.5)
        y = pipe(prompt_embeds=pe, pooled_prompt_embeds=po, latents=flux.pack(x), num_inference_steps=1,
                 guidance_scale=3.5, height=64, width=64, output_type="latent").images
        v = flux.velocity(pipe.transformer, x, torch.ones(1), pe, po, x.dtype, guidance=3.5)
    assert not torch.allclose(low, high)
    torch.testing.assert_close(flux.unpack(y, 8, 8), x - v)


def test_single_method_rules():
    base = ["--data", "x", "--out", "y", "--max_epochs", "1", "--save_each_epoch", "--min_lr", "1e-6"]
    assert train.parse(base + ["--methods", "sft"]).methods == "sft"
    with pytest.raises(SystemExit):
        train.parse(base + ["--methods", "dpo", "--n_t", "2"])
    with pytest.raises(SystemExit):
        train.parse(["--data", "x", "--out", "y", "--methods", "sft", "--resume"])
    with pytest.raises(SystemExit):
        train.parse(["--data", "x", "--out", "y", "--methods", "sft", "--resume_every", "5"])
    legacy = train.parse(["--data", "x", "--out", "y", "--methods", "pnapo,v01"])
    assert not hasattr(legacy, "pair_cfg") and not hasattr(legacy, "resume_every")


def test_parallel_arms_then_report(tmp_path, monkeypatch):
    """Base and two arms render in separate --no-summary calls; one summarize call reports all of them."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    tests = [tmp_path / "hpdv2_3.jsonl", tmp_path / "opdv1_2.jsonl"]
    for path, texts in zip(tests, (["a cat", "a dog\nin the rain ", "a cat"], ["a fox", "an owl"])):
        path.write_text("".join(json.dumps({"prompt": text}) + "\n" for text in texts))
    lora = {}
    pipe = tiny_flux()
    from peft import LoraConfig
    for i, name in enumerate(("sft", "dpo")):
        tr = tiny_flux().transformer
        torch.manual_seed(i)
        tr.add_adapter(LoraConfig(r=2, lora_alpha=2, init_lora_weights="gaussian", target_modules=["attn.to_q"]))
        for n, p in tr.named_parameters():
            if "lora_B" in n:
                p.data.normal_()
        from peft.utils import get_peft_model_state_dict
        path = tmp_path / name
        path.mkdir()
        type(pipe).save_lora_weights(path, transformer_lora_layers=get_peft_model_state_dict(tr))
        lora[name] = str(path)
    metrics = ",".join(ci.PAPER_METRICS)
    common = ["--model", flux.MODEL, "--revision", flux.REVISION, "--prompts", ",".join(map(str, tests)), "--n", "0",
              "--steps", "2",
              "--resolution", "64", "--batch", "2", "--scorers", metrics, "--strict", "--out", str(tmp_path / "eval")]

    def encode(ps):
        pe, po = fake_encode(ps)
        return dict(prompt_embeds=pe, pooled_prompt_embeds=po)

    for spec, name in (("base", "base"), (lora["sft"], "sft"), (lora["dpo"], "dpo")):
        args = ev.parse(common + ["--methods", spec, "--names", name, "--no-summary"])
        ev.generate_and_score(args, pipe=tiny_flux(), device="cpu", encode_fn=encode,
                              scorers=dict.fromkeys(ci.PAPER_METRICS, FakeReward()))
    root = Path(ev.proto_dir(args))
    assert not (root / "summary.json").exists()
    full = ev.parse(common + ["--methods", "base", lora["sft"], lora["dpo"], "--names", "base", "sft", "dpo",
                              "--summarize", "--table-reference", "sft", "--table-metrics", metrics,
                              "--report-means", "--bootstrap", "10"])
    summary = ev.summarize(full)
    assert set(summary["win_rate"]["all"]) == {"sft vs base", "dpo vs base", "sft vs dpo"}
    ci.run(root, repetitions=10)
    assert "SFT" in (root / "median-ci.md").read_text() and "Diffusion-DPO" in (root / "mean-ci.md").read_text()
    # Both prompt sets get their own table, with the same header, and their own intervals.
    assert summary["prompt_counts"] == {"hpdv2_3": 3, "opdv1_2": 2, "all": 5}
    table = (root / "summary.md").read_text()
    assert "### HPDv2 (3 prompts)" in table and "### OPDv1 (2 prompts)" in table
    assert table.count("| Method | PickScore Score | PickScore WR |") == 2
    intervals = json.loads((root / "mean-ci.json").read_text())
    assert {tag: part["n_prompts"] for tag, part in intervals.items()} == {"hpdv2_3": 3, "opdv1_2": 2}
    for tag, part in intervals.items():
        for arm in ("base", "sft", "dpo"):
            for metric in ci.PAPER_METRICS:
                assert part["scores"][arm][metric]["mean"] == pytest.approx(summary["mean"][tag][arm][metric])
    import showcase
    folder = showcase.run(root, ["base", "sft", "dpo"], "dpo", top=2, per_sheet=1, tile=32)
    picks = json.loads((folder / "selection.json").read_text())["picks"]
    assert [p["rank"] for p in picks] == [1, 2] and (folder / "sheet_02.jpg").stat().st_size
    assert picks[0]["wins"] >= picks[1]["wins"] and "| 1 |" in (folder / "README.md").read_text()


def test_out_of_memory_retries_with_checkpointing(tmp_path, monkeypatch):
    calls, codes = [], [train.OOM_EXIT, 0]
    monkeypatch.setattr(run, "launch", lambda script, args, check=True: calls.append(args) or codes.pop(0))
    folder = tmp_path / "train" / "flowratio"
    run.run_training(folder, ["--x"])
    assert calls == [["--x"], ["--x", "--gradient_checkpointing"]]
    assert json.loads((folder / "memory.json").read_text())["gradient_checkpointing"]
    # A requeued job starts with checkpointing straight away, and a second failure is not retried.
    codes[:] = [train.OOM_EXIT]
    with pytest.raises(subprocess.CalledProcessError):
        run.run_training(folder, ["--x"])
    assert calls[-1] == ["--x", "--gradient_checkpointing"] and len(calls) == 3
    codes[:] = [1]
    with pytest.raises(subprocess.CalledProcessError):
        run.run_training(tmp_path / "other", ["--y"])
    assert not (tmp_path / "other" / "memory.json").exists()


def test_train_cli_maps_out_of_memory(monkeypatch):
    def oom(argv=None):
        raise torch.cuda.OutOfMemoryError("simulated")

    monkeypatch.setattr(train, "main", oom)
    with pytest.raises(SystemExit) as exit_info:
        train.cli([])
    assert exit_info.value.code == train.OOM_EXIT
