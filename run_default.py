"""FLUX.1-dev on Slurm. Each worker owns one pair shard, one LoRA, or one eval shard."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from filelock import FileLock

import eval as ev
from pv01.protocol import PAPER_METRICS, check_shard
import gen_pairs
from pv01 import flux
from pv01.artifacts import checkpoint_identity, read_json, write_json
from pv01.data import is_val
from pv01.prompts import key, load_prompt_file
import train


ASSETS = Path(__file__).resolve().parent / "assets" / "flux1dev"
TRAIN_HASH = "0799d2cbc0b31cdfb18a2dc18bb7ed5da6ad77f72fd5fa2e593f47a860773cf2"
# Team subsets, preserving the supplied order and text. Original sources:
# zhwang/HPDv2 at b951743 (benchmark/{anime,concept-art,paintings,photo}.json; 31 of its 3,200 prompts are repeats) and
# data-is-better-together/open-image-preferences-v1-binarized at 421d9b4 (train split).
TEST_SETS = {
    "hpdv2_1500.jsonl": (1500, "b58fa6e9a91be2f88531ff0c9ecc28c4df3b19b0accab5e884a42921d6a05a23"),
    "opdv1_2000.jsonl": (2000, "bb6588a5f0a27b7fdfbbc64ed5e55402dc189bfdf8ac2f74a60a979260b45543"),
}
TEST = sum(count for count, _ in TEST_SETS.values())
N, HOLDOUT, EPOCHS = 15000, 20, 2
TRAIN = sum(not is_val(i, HOLDOUT) for i in range(N))
METHODS = ("flowratio", "pnapo", "sft", "dpo")
FLAGS = {"flowratio": "v033", "pnapo": "pnapo", "sft": "sft", "dpo": "dpo"}
TASKS = ("pairs", "base", *METHODS, "report")
EVAL_DIR = "eval_full"
SHARDS = 8

# Inference = the example on the FLUX.1-dev model card (https://huggingface.co/black-forest-labs/FLUX.1-dev):
#   height=1024, width=1024, guidance_scale=3.5, num_inference_steps=50, max_sequence_length=512, bfloat16
# `cfg` is FLUX's distilled guidance_scale. True CFG (true_cfg_scale) stays off, its default. PNAPO itself samples with
# guidance 1 (Sec. 5.1, App. E.1); that is the one paper setting replaced here.
#
# PNAPO, SFT and DPO = PNAPO paper: AdamW, lr 1e-6 with a 500-step linear warmup and no decay (none is reported),
# beta 2000, LoRA rank 32, 8 pairs per update (8 GPUs x 1 there, 1 GPU x 8 accumulation here), t ~ U(0, 1), and
# (n1, n2) = (1000, 2000) for PNAPO's beta schedule (Table 7). min_lr = lr keeps the rate constant after warmup.
# FlowRatio = run_flux_v033.py: lr 2e-6 held to the end of epoch 1, cosine to 4e-7, beta 2000, --n_t 4, winner cap 0.15.
# The paper does not report the training length. All four methods train for two epochs on the same 14,718 pairs.
#
# Measured on H100. Keep 8 pairs per full update and all 14,718 rows.
MODELS = {
    "flux": dict(
        label="FLUX.1-dev", model=flux.MODEL, revision=flux.REVISION,
        components=("scheduler", "text_encoder", "text_encoder_2", "tokenizer", "tokenizer_2", "transformer", "vae"),
        cfg=3.5, steps=50, pair_resolution=1024, pair_tokens=512,
        resolution=1024, max_sequence_length=512, eval_precision="bf16", eval_batch=2, score_batch=16,
        generation=dict(batch_images=4, text_batch=8, vae_batch=2),
        beta=2000, effective_batch=8, warmup=500, resume_every=50, keep_every=250,
        n1=1000, n2=2000,
        lr=dict(flowratio=("2e-6", "4e-7"), pnapo=("1e-6", "1e-6"), sft=("1e-6", "1e-6"), dpo=("1e-6", "1e-6")),
    ),
}


def schedule(spec):
    updates = math.ceil(TRAIN / spec["effective_batch"])
    return updates, updates * EPOCHS


def common(spec):
    return ["--model", spec["model"], "--revision", spec["revision"], "--require_cuda"]


def verified_input(name, expected):
    data = (ASSETS / name).read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected checksum for {name}. Restore the original file with LF line endings.")
    return data


def freeze(dest, expected):
    """Copy one verified prompt file next to the results, or check the copy that is already there."""
    data = verified_input(dest.name, expected)
    if not dest.exists():
        tmp = dest.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(dest)
    if dest.read_bytes() != data:
        raise ValueError(f"Unexpected prompt file {dest}")
    return dest


def freeze_inputs(out):
    folder = out / EVAL_DIR
    folder.mkdir(exist_ok=True)
    with FileLock(str(folder / ".freeze.lock")):         # several jobs may start at the same time
        dest = freeze(out / "train_prompts.jsonl", TRAIN_HASH)
        tests = [freeze(folder / name, digest) for name, (_, digest) in TEST_SETS.items()]
    prompts = load_prompt_file(str(dest))
    keys = set(map(key, prompts))
    if len(prompts) != N or len(keys) != N or "" in keys:
        raise ValueError("Missing or duplicate training prompts")
    for test in tests:
        texts = load_prompt_file(str(test))
        if len(texts) != TEST_SETS[test.name][0] or keys.intersection(map(key, texts)):
            raise ValueError(f"{test}: wrong prompt count, or prompts that are also in the training set")
    return prompts, dest, tests


def eval_args(spec, tests, methods, names):
    return [*common(spec), "--num_shards", str(SHARDS), "--prompts", ",".join(map(str, tests)), "--out", str(tests[0].parent),
            "--n", "0", "--seeds", "0", "--methods", *methods, "--names", *names, "--resolution", str(spec["resolution"]),
            "--steps", str(spec["steps"]), "--cfg", f"{spec['cfg']:g}",
            "--max_sequence_length", str(spec["max_sequence_length"]), "--batch", str(spec["eval_batch"]),
            "--score-batch", str(spec["score_batch"]), "--precision", spec["eval_precision"], "--strict",
            "--scorers", ",".join(PAPER_METRICS)]


def plan(name, out, prompts, tests):
    spec = MODELS[name]
    updates, end = schedule(spec)
    generation = [*common(spec), "--out", str(out / "pairs"), "--prompts", str(prompts),
                  "--n_prompts", str(N), "--num_shards", str(SHARDS), "--save_png_first", str(N), "--base_seed", "0", "--k", "2",
                  "--cfg", f"{spec['cfg']:g}", "--steps", str(spec["steps"]),
                  "--resolution", str(spec["pair_resolution"]), "--max_sequence_length", str(spec["pair_tokens"]),
                  *(x for k, v in spec["generation"].items() for x in (f"--{k}", str(v))), "--label_reward", "hpsv2"]
    jobs, evaluate = {}, {"base": eval_args(spec, tests, ["base"], ["base"]) + ["--no-summary"]}
    for method in METHODS:
        flag = FLAGS[method]
        folder = out / "train" / method
        peak, floor = spec["lr"][method]
        if method == "flowratio":
            extra = ["--n_t", "4", "--winner_cap", "0.15", "--winner_decay", "0.9"]
        elif method == "pnapo":
            extra = ["--n_t", "1", "--n1", str(spec["n1"]), "--n2", str(spec["n2"])]
        else:
            extra = ["--n_t", "1"]
        batch = 1 if method == "sft" else 2
        if method != "sft":
            extra.append("--gradient_checkpointing")
        jobs[method] = [*common(spec), "--data", str(out / "pairs" / "shard_*"), "--out", str(folder),
                        "--methods", flag, "--finetune", "lora", "--rank", "32", "--lora_alpha", "32",
                        "--beta", str(spec["beta"]), "--lr", peak, "--min_lr", floor, "--warmup", str(spec["warmup"]),
                        "--batch_pairs", str(batch), "--grad_accum", str(2 if method == "flowratio" else spec["effective_batch"] // batch),
                        "--max_epochs", str(EPOCHS), "--dr_scale", "100", "--t_mode", "uniform", *extra,
                        "--val_permille", str(HOLDOUT), "--val_pairs", "32", "--val_batch_pairs", "1",
                        "--val_every", str(end), "--save_each_epoch", "--resume",
                        "--resume_every", str(spec["resume_every"]), "--keep_every", str(spec["keep_every"]),
                        "--pair_cfg", f"{spec['cfg']:g}",
                        "--mixed_precision", "bf16", "--num_workers", "4", "--seed", "0"]
        train.parse(jobs[method])
        evaluate[method] = eval_args(spec, tests, [str(final_path(out, method))], [method]) + ["--no-summary"]
    if len(ev.load_eval_prompts(ev.parse(evaluate["base"]))) != TEST:
        raise ValueError("Wrong evaluation prompt count")
    sampler = {k: spec[k] for k in ("cfg", "steps", "pair_resolution", "pair_tokens", "resolution",
                                    "max_sequence_length", "eval_precision")}
    return dict(key=name, model=spec["model"], revision=spec["revision"], sampler=sampler, train_hash=TRAIN_HASH,
                test_sets={file: digest for file, (_, digest) in TEST_SETS.items()},
                train_pairs=TRAIN, updates_per_epoch=updates, updates=end,
                generate=generation, train=jobs, evaluate=evaluate)


def final_path(out, method):
    return out / "train" / method / FLAGS[method] / "final"


def check_assets(spec, need_eval, download=False):
    from diffusers import DiffusionPipeline, FlowMatchEulerDiscreteScheduler
    from huggingface_hub import hf_hub_download, snapshot_download
    from safetensors import safe_open
    from transformers import AutoTokenizer

    if download:
        patterns = [f"{part}/*.{ext}" for part in spec["components"] for ext in ("json", "txt", "model", "safetensors")]
        snapshot_download(spec["model"], revision=spec["revision"], allow_patterns=["model_index.json", *patterns],
                          max_workers=2, token=True)
    hf_hub_download("xswu/HPSv2", "HPS_v2.1_compressed.pt", local_files_only=not download, token=False)
    if need_eval:
        from scripts.prepare_h100_metrics import prepare_metrics
        from pv01.rewards import LINEAR_DPO_CLIP_REPO, LINEAR_DPO_CLIP_REVISION, LINEAR_DPO_CLIP_WEIGHTS
        prepare_metrics(local_files_only=not download)
        hf_hub_download(LINEAR_DPO_CLIP_REPO, LINEAR_DPO_CLIP_WEIGHTS,
                        revision=LINEAR_DPO_CLIP_REVISION, local_files_only=not download, token=False)
    from hpsv2.src.open_clip import get_tokenizer
    get_tokenizer("ViT-H-14")([spec["label"]])
    path = Path(DiffusionPipeline.download(spec["model"], revision=spec["revision"], local_files_only=True))
    cfg = read_json(path / "transformer/config.json")
    if not cfg["guidance_embeds"] or cfg["in_channels"] != 64 or cfg["joint_attention_dim"] != 4096:
        raise ValueError("Expected FLUX.1-dev with guidance embedding and packed 16-channel latent grids")
    FlowMatchEulerDiscreteScheduler.from_pretrained(path / "scheduler", local_files_only=True)
    for component in spec["components"]:
        directory = path / component
        if component.startswith("tokenizer"):
            AutoTokenizer.from_pretrained(directory, local_files_only=True)
            continue
        if component == "scheduler":
            continue
        read_json(directory / "config.json")
        prefix = "model" if component.startswith("text") else "diffusion_pytorch_model"
        index = directory / (prefix + ".safetensors.index.json")
        shards = set(read_json(index)["weight_map"].values()) if index.exists() else {prefix + ".safetensors"}
        for file in shards:
            with safe_open(directory / file, framework="pt", device="cpu") as f:
                if not f.keys():
                    raise ValueError(f"Empty weights in {directory / file}")
    print(f"Offline {spec['label']} ready at {path}", flush=True)


def flow_gpus():
    value = os.environ.get("FLOW_GPUS", "2")
    if value not in ("2", "4"):
        raise ValueError("FLOW_GPUS must be 2 or 4")
    return int(value)


def launch(script, args, check=True):
    env = dict(os.environ, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        env.pop(name, None)
    launcher = []
    if script == "train.py" and "v033" in args:
        launcher = ["-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={flow_gpus()}"]
    return subprocess.run([sys.executable, "-u", *launcher, str(Path(__file__).with_name(script)), *args],
                          check=check, env=env).returncode


def run_training(folder, args):
    """Use measured settings; allow one SFT fallback to checkpointing."""
    memo = folder / "memory.json"
    checkpointing = "--gradient_checkpointing" in args or (memo.exists() and read_json(memo)["gradient_checkpointing"])
    args = [a for a in args if a != "--gradient_checkpointing"]
    while True:
        code = launch("train.py", args + ["--gradient_checkpointing"] * checkpointing, check=False)
        if code == 0:
            return
        if code != train.OOM_EXIT or checkpointing:
            raise subprocess.CalledProcessError(code, ["train.py", *args])
        checkpointing = True
        folder.mkdir(parents=True, exist_ok=True)
        write_json(memo, dict(gradient_checkpointing=True, reason="CUDA out of memory without it"))
        print(f"{folder.name}: out of GPU memory, resuming with gradient checkpointing", flush=True)


def verified_pairs(out, config, texts, shards=range(SHARDS)):
    """Audit finished shards and return their pair count. Methods check all shards, so none trains on partial data."""
    total = 0
    for shard in shards:
        generation = vars(gen_pairs.parse([*config["generate"], "--shard", str(shard)]))
        if not (out / "pairs" / f"shard_{shard:02d}" / "info.json").exists():
            raise FileNotFoundError(f"No shard {shard} in {out / 'pairs'}. Run the pairs task for it first.")
        audit = check_shard(out, {"generation": generation}, texts, shard)
        ev.check_cache(out / f"pairs_verified_{shard:02d}.json", audit)
        total += audit["pairs"]
    return total


def train_method(out, config, method):
    folder = out / "train" / method
    flag = FLAGS[method]
    adapter = folder / flag
    receipt = folder / "completed.json"
    # Preserve the shared plan created by the original pair-generation jobs.
    args = list(config["train"][method])
    if method == "flowratio":
        world = flow_gpus()
        meta_path = folder / "args.json"
        if meta_path.exists() and read_json(meta_path)["world"] != world:
            raise ValueError("Resume with the original FLOW_GPUS or use a new WORK")
        args[args.index("--grad_accum") + 1] = str(4 // world)
        print(f"FlowRatio: {world} ranks x 2 pairs x {4 // world} accumulation", flush=True)
    if not receipt.exists():
        run_training(folder, args)
    meta = read_json(folder / "args.json")
    with (folder / "log.jsonl").open(encoding="utf-8") as f:
        last = json.loads(f.readlines()[-1])
    updates, end = config["updates_per_epoch"], config["updates"]
    keep = MODELS[config["key"]]["keep_every"]
    checkpoints = sorted({*range(keep, end, keep), *range(updates, end + 1, updates)})
    checkpoints = [adapter / f"checkpoint-{step}" for step in checkpoints]
    if (meta["n_train"] != TRAIN or meta["max_steps"] != end or last["step"] != end
            or last["pairs_seen"] != EPOCHS * TRAIN or not (adapter / "final").samefile(checkpoints[-1])
            or set(adapter.glob("checkpoint-*")) != set(checkpoints)):
        raise ValueError(f"Incomplete training for {method}")
    for checkpoint in checkpoints:
        for file in ("pytorch_lora_weights.safetensors", "training_state.pt"):
            if not (checkpoint / file).stat().st_size:
                raise ValueError(f"Missing {checkpoint / file}")
    ev.check_cache(receipt, dict(args=args, checkpoints=[checkpoint_identity(p) for p in checkpoints]))
    print(f"{method}: LoRA ready at {adapter / 'final'}", flush=True)


def report(out, name, config, tests):
    """Summarize base plus every arm whose test scores are complete."""
    import report_ci as ci

    spec = MODELS[name]
    root = Path(ev.proto_dir(ev.parse(config["evaluate"]["base"])))
    ready = []
    for method in METHODS:
        rows = 0
        for path in (root / method).glob("scores.shard*.jsonl"):
            with path.open(encoding="utf-8") as f:
                rows += sum(1 for _ in f)
        if (out / "train" / method / "completed.json").exists() and rows == TEST:
            ready.append(method)
        else:
            raise RuntimeError(f"{method}: missing training receipt or {rows}/{TEST} scores")
    methods = ["base", *(str(final_path(out, m)) for m in ready)]
    names = ["base", *ready]
    reference = ready[0] if ready else "base"
    args = eval_args(spec, tests, methods, names) + ["--summarize", "--bootstrap", "10000"]
    if ready:
        args += ["--table-reference", reference, "--table-metrics", ",".join(PAPER_METRICS), "--report-means"]
    cfg = ev.parse(args)
    summary = ev.summarize(cfg)
    if summary["n_images_per_method"] != TEST:
        raise ValueError("Incomplete evaluation")
    root = Path(ev.proto_dir(cfg))
    ci.run(root, repetitions=cfg.bootstrap)
    if "flowratio" in ready:
        import showcase
        columns = ["base", *(m for m in ("sft", "dpo", "pnapo", "flowratio") if m in ready)]
        showcase.run(root, columns, "flowratio")
    write_json(out / "report.json", dict(model=spec["label"], arms=names, report=str(root / "summary.md"),
                                         images_per_model=TEST, prompt_counts=summary["prompt_counts"],
                                         win_rate=summary["win_rate"]))
    print(f"Report for {', '.join(names)} in {root / 'summary.md'}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=tuple(MODELS), default="flux")
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="parent directory for the experiments")
    parser.add_argument("--shard", type=int, choices=range(SHARDS), help="generation or evaluation shard")
    parser.add_argument("--phase", choices=("train","eval"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true", help="verify inputs and the offline cache, then exit")
    mode.add_argument("--download", action="store_true", help="download weights and metric models, then exit")
    args = parser.parse_args(argv)
    if not (args.download or args.prepare_only):
        if args.task in METHODS and not args.phase:
            parser.error("choose --phase train or eval")
        if args.task == "base" and args.phase != "eval":
            parser.error("base requires --phase eval")
        if args.task in ("pairs","report") and args.phase:
            parser.error("unexpected phase")
        if (args.task == "pairs" or args.phase == "eval") != (args.shard is not None):
            parser.error("only pair generation and evaluation require --shard")
    spec = MODELS[args.model]
    out = args.runs.resolve() / f"{args.model}_default"
    (out / "locks").mkdir(parents=True, exist_ok=True)
    texts, prompts, tests = freeze_inputs(out)
    config = plan(args.model, out, prompts, tests)
    ev.check_cache(out / "plan.json", config)
    print(f"Experiment {out}: {spec['label']}, task {args.task}", flush=True)
    print(f"{N} pairs, {TRAIN} train, {N - TRAIN} held out, {config['updates']} updates per method, "
          f"{TEST} test prompts. Sampler {config['sampler']}", flush=True)
    if args.task != "report" or args.download:
        check_assets(spec, need_eval=args.download or args.phase == "eval" or args.prepare_only, download=args.download)
    if args.prepare_only or args.download:
        return
    lock = f"{args.task}-{args.phase}-{args.shard}"
    with FileLock(str(out / "locks" / f"{lock}.lock"), timeout=0):
        if args.task == "report":
            report(out, args.model, config, tests)
            return
        import torch
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Expected a BF16 CUDA device")
        if args.task == "pairs":
            launch("gen_pairs.py", [*config["generate"], "--shard", str(args.shard)])
            count = verified_pairs(out, config, texts, [args.shard])
            print(f"Verified {count} pairs in {out / 'pairs'}, shard {args.shard}", flush=True)
            return
        if args.phase == "train":
            if verified_pairs(out, config, texts) != N:
                raise RuntimeError("Incomplete pair set")
            train_method(out, config, args.task)
            return
        if args.task != "base" and not (out / "train" / args.task / "completed.json").is_file():
            raise RuntimeError("Missing training receipt")
        launch("eval.py", [*config["evaluate"][args.task], "--shard", str(args.shard)])
        print(f"Finished {args.task} evaluation shard {args.shard}", flush=True)


if __name__ == "__main__":
    main()
