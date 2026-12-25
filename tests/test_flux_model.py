"""FLUX.1-dev path with a real tiny transformer and deterministic fake text and rewards."""
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

import eval as ev
import gen_pairs
import report_ci as ci
import train
from pv01 import flux
from pv01.protocol import check_shard
from pv01.rewards import FakeReward
from tiny import FLUX_CFG, fake_encode, tiny_flux


def test_flux_velocity_matches_euler():
    pipe = tiny_flux()
    pipe.set_progress_bar_config(disable=True)
    x = torch.randn(2, 16, 8, 8)
    pe, po = fake_encode(["a", "b"])
    with torch.no_grad():
        y = pipe(prompt_embeds=pe, pooled_prompt_embeds=po, latents=flux.pack(x),
                 num_inference_steps=1, guidance_scale=1., height=64, width=64, output_type="latent").images
        v = flux.velocity(pipe.transformer, x, torch.ones(2), pe, po, x.dtype, guidance=1.)
    torch.testing.assert_close(flux.unpack(y, 8, 8), x - v)


def test_flux_bf16_pair_audit(tmp_path):
    prompts = ["A cat", "A dog"]
    path = tmp_path / "prompts.txt"
    path.write_text("\n".join(prompts))
    args = gen_pairs.parse(["--model", flux.MODEL, "--revision", flux.REVISION,
                            "--prompts", str(path), "--steps", "3", "--resolution", "64",
                            "--out", str(tmp_path / "pairs"), "--batch_images", "4"])
    pipe = tiny_flux().to(dtype=torch.bfloat16)
    gen_pairs.run(args, pipe=pipe, device="cpu", encode_fn=fake_encode, scorers={"hpsv2": FakeReward()})
    audit = check_shard(tmp_path, {"generation": vars(args)}, prompts, 0)
    assert audit["pairs"] == 2 and len(audit["t_grid"]) == 3


def test_flux_lora_renders_and_scores(tmp_path, monkeypatch):
    """A trained FLUX LoRA loads into the evaluation pipeline and changes the images."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    prompts = tmp_path / "train.txt"
    prompts.write_text("".join(f"A drawing of object {i}\n" for i in range(20)))
    common = ["--model", flux.MODEL, "--revision", flux.REVISION]
    args = gen_pairs.parse(common + ["--prompts", str(prompts), "--steps", "2", "--resolution", "64",
                                     "--out", str(tmp_path / "pairs"), "--batch_images", "4"])
    data = gen_pairs.run(args, pipe=tiny_flux(), device="cpu", encode_fn=fake_encode,
                         scorers={"hpsv2": FakeReward()})
    cfg = tmp_path / "tiny.json"
    cfg.write_text(json.dumps(FLUX_CFG))
    out = tmp_path / "train" / "pnapo"
    train.main(common + ["--data", data, "--out", str(out), "--methods", "pnapo", "--transformer_config", str(cfg),
                         "--max_epochs", "1", "--batch_pairs", "1", "--grad_accum", "4", "--rank", "4",
                         "--lora_alpha", "4", "--lr", "1e-3", "--min_lr", "1e-4", "--warmup", "1",
                         "--save_each_epoch", "--resume", "--beta", "50", "--n_t", "1", "--t_mode", "uniform",
                         "--num_workers", "0", "--val_pairs", "2", "--val_every", "100", "--log_every", "1",
                         "--val_permille", "150"])
    final = out / "pnapo" / "final"
    weights = load_file(str(final / "pytorch_lora_weights.safetensors"))
    assert any(w.count_nonzero() for k, w in weights.items() if "lora_B" in k)
    test = tmp_path / "opdv1_2.txt"
    test.write_text("a cat\na dog\n")
    metrics = ",".join(ci.PAPER_METRICS)
    args = ev.parse(common + ["--prompts", str(test), "--steps", "2", "--resolution", "64", "--batch", "2",
                              "--methods", "base", str(final), "--names", "base", "pnapo", "--scorers", metrics,
                              "--table-metrics", metrics, "--strict", "--report-means", "--table-reference",
                              "pnapo", "--bootstrap", "10", "--out", str(tmp_path / "eval")])

    def encode(ps):
        pe, po = fake_encode(ps)
        return dict(prompt_embeds=pe, pooled_prompt_embeds=po)

    ev.generate_and_score(args, pipe=tiny_flux(), device="cpu", encode_fn=encode,
                          scorers=dict.fromkeys(ci.PAPER_METRICS, FakeReward()))
    ev.summarize(args)
    root = Path(ev.proto_dir(args))
    ci.run(root, repetitions=10)
    assert ev.image_path(root / "base", 0, 0).read_bytes() != ev.image_path(root / "pnapo", 0, 0).read_bytes()
