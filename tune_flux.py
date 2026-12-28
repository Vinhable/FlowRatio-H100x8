"""Tune existing FLUX.1-dev v0.3.3 adapters on held-out prompts, then evaluate once."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import random

from filelock import FileLock
import numpy as np
import torch

import eval as ev
import run_default as run
from pv01.artifacts import checkpoint_identity, read_json, write_json
from pv01.data import is_val
from pv01.flux_tuning import CONTROLS, GATE, STOCK, confirm, markdown, screen, test_report
from pv01.protocol import PAPER_METRICS

SPEC = run.MODELS["flux"]
EPOCH, END = run.schedule(SPEC)
FOLDER = "tune_v033"
# Each triple covers the first 10, middle 30 and last 10 denoising updates.
GRID = {
    "fr_e1_x2": (EPOCH, 2., 2., 2.),
    "fr_e1_x4": (EPOCH, 4., 4., 4.),
    "fr_x1p5": (END, 1.5, 1.5, 1.5),
    "fr_x2p5": (END, 2.5, 2.5, 2.5),
    "fr_x4p5": (END, 4.5, 4.5, 4.5),
    "fr_early": (END, 4., 2., 1.),
    "fr_middle": (END, 1., 4., 1.),
    "fr_late": (END, 1., 2., 4.),
}
LR_GRID = {
    "fr_lr3_e1": (EPOCH, 1., 1., 1.),
    "fr_lr3": (END, 1., 1., 1.),
    "fr_lr3_x2p5": (END, 2.5, 2.5, 2.5),
}
ALL_GRID = {**GRID, **LR_GRID}
DEV_SEEDS = {"screen": 101, "confirm": 102}


def schedule(name):
    _, start, middle, end = ALL_GRID[name]
    return [start] * 10 + [middle] * 30 + [end] * 10


def dev_indices():
    # gen_pairs stripes global indices over shards. PairDataset iterates in
    # shard-major order and limits validation to the first 32 held-out rows.
    held = [i for shard in range(run.SHARDS) for i in range(shard, run.N, run.SHARDS)
            if is_val(i, run.HOLDOUT)]
    rest = held[32:]
    if len(rest) != 250:
        raise ValueError("Unexpected split. Check the run_default training protocol.")
    random.Random(731).shuffle(rest)
    return {"screen": rest[:96], "confirm": rest[96:]}


def adapter(out, name):
    if name == "base":
        return "base"
    if name in ALL_GRID:
        source = out / FOLDER / "lr3" if name in LR_GRID else out
        return str(run.final_path(source, STOCK).parent / f"checkpoint-{ALL_GRID[name][0]}")
    return str(run.final_path(out, name))


def lr_plan(out, plan):
    """Isolate one LR ablation. Preserve the original data, v033 loss and all other settings."""
    args = list(plan["train"][STOCK])
    for flag, value in (("--lr", "3e-6"), ("--min_lr", "6e-7"),
                        ("--out", str(out / FOLDER / "lr3" / "train" / STOCK))):
        args[args.index(flag) + 1] = value
    return dict(train={STOCK: args}, key="flux", updates_per_epoch=EPOCH, updates=END)


def verify_checkpoints(source):
    receipt = read_json(source / "train" / STOCK / "completed.json")
    path = run.final_path(source, STOCK)
    if not path.samefile(path.parent / f"checkpoint-{END}"):
        raise ValueError(f"Unexpected final checkpoint in {source}")
    identities = {}
    for step in (EPOCH, END):
        ckpt = path.parent / f"checkpoint-{step}"
        identity = checkpoint_identity(ckpt)
        if not (ckpt / "pytorch_lora_weights.safetensors").is_file() or identity not in receipt["checkpoints"]:
            raise ValueError(f"Missing or changed training checkpoint {ckpt}")
        identities[str(step)] = identity
    return identities


def prepare(out, *, train=False):
    """Check training provenance. Do not open any test scores during selection."""
    plan = read_json(out / "plan.json")
    texts, prompts, tests = run.freeze_inputs(out)
    if plan != run.plan("flux", out, prompts, tests):
        raise ValueError("Expected the original run_default FLUX plan in the same WORK directory")
    identities = {STOCK: verify_checkpoints(out)}
    root = out / FOLDER
    root.mkdir(exist_ok=True)
    extra = root / "lr3"
    grid = GRID
    if train:
        if (root / "design.json").exists() and not (extra / "plan.json").exists():
            raise ValueError("Choose the LR ablation before starting the dev search")
        extra.mkdir(exist_ok=True)
        with FileLock(str(extra / ".train.lock"), timeout=0):
            recipe = lr_plan(out, plan)
            ev.check_cache(extra / "plan.json", recipe)
            if not (extra / "train" / STOCK / "completed.json").exists():
                if torch.cuda.device_count() != run.flow_gpus() or not torch.cuda.is_bf16_supported():
                    raise RuntimeError("Expected FLOW_GPUS visible BF16 GPUs for v033 training")
                run.check_assets(SPEC, need_eval=False)
                if run.verified_pairs(out, plan, texts) != run.N:
                    raise RuntimeError("Incomplete original pairs")
            run.train_method(extra, recipe, STOCK)
    if (extra / "plan.json").exists():
        if read_json(extra / "plan.json") != lr_plan(out, plan):
            raise ValueError("Unexpected LR ablation plan")
        identities["lr3"] = verify_checkpoints(extra)
        grid = ALL_GRID
    split = dev_indices()
    manifest = dict(source=run.TRAIN_HASH, checkpoints=identities, split=split, seeds=DEV_SEEDS,
                    grid={n: dict(step=g[0], scales=schedule(n)) for n, g in grid.items()},
                    gate=GATE, metrics=list(PAPER_METRICS), reference=STOCK, version=2)
    ev.check_cache(root / "design.json", manifest)
    with FileLock(str(root / ".split.lock")):
        for stage, indices in split.items():
            path = root / f"{stage}.jsonl"
            data = "".join(json.dumps(dict(prompt=texts[i], index=i)) + "\n" for i in indices).encode()
            if not path.exists():
                tmp = path.with_suffix(".tmp")
                tmp.write_bytes(data)
                tmp.replace(path)
            if path.read_bytes() != data:
                raise ValueError(f"Changed dev prompt order in {path}")
    return tests


def arguments(out, tests, stage, names, shard=0):
    if stage != "original" and not set(names).issubset({STOCK, *ALL_GRID}):
        raise ValueError("Only FlowRatio can be rendered by this tuner")
    dev = stage in DEV_SEEDS
    prompts = [out / FOLDER / f"{stage}.jsonl"] if dev else tests
    paths = [adapter(out, n) for n in names]
    a = ev.parse(run.eval_args(SPEC, prompts, paths, list(names)) + ["--shard", str(shard), "--no-summary"])
    if stage != "original":
        a.out = str(out / FOLDER / stage)
    if dev:
        a.seeds = [DEV_SEEDS[stage]]
    a.flux_lora_schedules = {n: schedule(n) for n in names if n in ALL_GRID}
    return a


def read_matrix(args):
    records, keys, metrics = ev.read_scores(args)
    if tuple(metrics) != PAPER_METRICS or keys != [(i, args.seeds[0]) for i in range(len(keys))]:
        raise ValueError("Expected one paired sample per prompt and all five reward models")
    return {name: np.array([[rows[k][metric] for metric in metrics] for k in keys], dtype=np.float64)
            for name, rows in records.items()}


def render(args):
    if not set(args.names).issubset({STOCK, *ALL_GRID}) or "base" in args.methods:
        raise ValueError("Only FlowRatio can be rendered by this tuner")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("FLUX tuning requires a BF16 CUDA device")
    run.check_assets(SPEC, need_eval=True)
    ev.generate_and_score(args)


def execute(out, tests, task, shard):
    root = out / FOLDER
    grid = read_json(root / "design.json")["grid"]
    if task in ("plan", "train"):
        print(f"{root}: {len(grid)} challengers, 96 screen + 154 confirmation prompts. "
              f"{(len(grid) + 1) * 96 + 2 * 154} dev images. "
              f"At most {run.TEST} new test images.")
        return
    first = arguments(out, tests, "screen", (STOCK, *grid), shard)
    if task == "screen":
        render(first)
        return
    ranking = screen(read_matrix(first))
    ev.check_cache(root / "screen.json", ranking)
    candidate = ranking["candidate"]
    second = arguments(out, tests, "confirm", (STOCK, candidate), shard)
    if task == "confirm":
        render(second)
        return
    choice = confirm(read_matrix(second), candidate)
    selected = choice["selected"]
    choice["deployment"] = dict(
        model=SPEC["model"], revision=SPEC["revision"],
        checkpoint=str(Path(adapter(out, selected)).resolve()),
        scales=schedule(selected) if selected != STOCK else [1.] * SPEC["steps"],
        steps=SPEC["steps"], guidance_scale=SPEC["cfg"], resolution=SPEC["resolution"],
        max_sequence_length=SPEC["max_sequence_length"], precision=SPEC["eval_precision"],
    )
    ev.check_cache(root / "selection.json", choice)
    print(f"Dev challenger {candidate}, selected {selected}, WR vs stock {choice['macro_wr']:.2f}%, {choice['checks']}")
    if task == "select":
        return

    # No test score access before the decision is locked. Verify all original
    # arms before paying for a full render. Never modify their images or scores.
    original = arguments(out, tests, "original", CONTROLS)
    if task == "test" and selected == STOCK:
        print("Confirmation failed. No test images to generate.")
        return
    scores = read_matrix(original)
    ev.check_cache(root / "reference_scores.json", {
        name: sha256(rows.astype("<f8", copy=False).tobytes()).hexdigest()
        for name, rows in scores.items()
    })
    if selected != STOCK:
        tuned = arguments(out, tests, "test", [selected], shard)
        if task == "test":
            render(tuned)
            return
        scores.update(read_matrix(tuned))

    tags = np.array([tag for tag, _ in ev.load_eval_prompts(original)])
    reports = {}
    for path in tests:
        mask = tags == path.stem
        if mask.sum() != run.TEST_SETS[path.name][0]:
            raise ValueError(f"Unexpected number of prompts for {path}")
        reports[path.stem] = test_report({n: x[mask] for n, x in scores.items()}, selected)
    write_json(root / "results.json", reports)
    (root / "results.md").write_text(markdown(reports), encoding="utf-8")
    print(root / "results.md")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("plan", "train", "screen", "confirm", "select", "test", "report"))
    parser.add_argument("--runs", type=Path, default=Path(os.environ.get("WORK", "work")) / "runs")
    parser.add_argument("--shard", type=int, choices=range(run.SHARDS))
    args = parser.parse_args(argv)
    if (args.task in ("screen", "confirm", "test")) != (args.shard is not None):
        parser.error("Use --shard only and always for screen, confirm and test")
    out = args.runs.resolve() / "flux_default"
    tests = prepare(out, train=args.task == "train")
    with FileLock(str(out / FOLDER / f".{args.task}-{args.shard}.lock"), timeout=0):
        execute(out, tests, args.task, args.shard or 0)


if __name__ == "__main__":
    main()
