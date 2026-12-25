"""Candidate qualitative figures: one column per model, the prompt under each row (PNAPO Fig. style).

  python showcase.py <eval protocol dir> --names base sft dpo pnapo flowratio --highlight flowratio

Prompts are ranked by how many (comparator, metric) duels the highlighted model wins on the same noise, then by
its mean standardized margin. The sheets are candidates for a person to pick from; the full-size PNGs stay in the
evaluation folders under the same prompt index.
"""
from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from eval import image_path, model_labels, set_label
from pv01.protocol import PAPER_METRICS
from pv01.artifacts import read_json, write_json


def load(root, names):
    scores = {}
    for name in names:
        rows = {}
        for path in sorted((root / name).glob("scores.shard*.jsonl")):
            with path.open(encoding="utf-8") as f:
                for row in map(json.loads, f):
                    rows[row["i"], row["s"]] = [row[m] for m in PAPER_METRICS]
        scores[name] = rows
    keys = sorted(set.intersection(*(set(rows) for rows in scores.values())))
    if not keys:
        raise ValueError(f"No prompt is scored for every model in {root}")
    return keys, {name: np.asarray([scores[name][k] for k in keys], dtype=np.float64) for name in names}


def rank(keys, arrays, highlight):
    target = arrays[highlight]
    others = [a for name, a in arrays.items() if name != highlight]
    spread = np.std(np.concatenate(list(arrays.values())), axis=0) + 1e-12
    wins = sum((target > a).sum(axis=1) for a in others)
    margin = sum(((target - a) / spread).mean(axis=1) for a in others) / len(others)
    order = np.lexsort((-margin, -wins))
    return order, wins, margin, len(others) * len(PAPER_METRICS)


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                       # Pillow < 10.1
        return ImageFont.load_default()


def sheet(root, names, labels, rows, prompts, tile, path):
    pad, caption_lines = 8, 3
    head, caption = 28, 14 * caption_lines + pad
    width = pad + len(names) * (tile + pad)
    canvas = Image.new("RGB", (width, head + len(rows) * (tile + caption + pad)), "white")
    draw = ImageDraw.Draw(canvas)
    title, text = font(20), font(12)
    for j, name in enumerate(names):
        draw.text((pad + j * (tile + pad) + tile // 2, head // 2), labels.get(name, name), fill="black",
                  font=title, anchor="mm")
    for r, (i, s) in enumerate(rows):
        y = head + r * (tile + caption + pad)
        for j, name in enumerate(names):
            with Image.open(image_path(root / name, i, s)) as im:
                canvas.paste(im.convert("RGB").resize((tile, tile), Image.LANCZOS), (pad + j * (tile + pad), y))
        chars = max(20, (width - 2 * pad) // 7)
        lines = textwrap.wrap(f"#{i}: {prompts[i][1]}", chars)[:caption_lines]
        draw.multiline_text((pad, y + tile + 4), "\n".join(lines), fill="black", font=text, spacing=2)
    canvas.save(path, quality=92)


def run(root, names, highlight, top=48, per_sheet=6, tile=256):
    root = Path(root)
    prompts = read_json(root / "prompts.json")
    protocol = read_json(root / "protocol.json")
    labels = model_labels(argparse.Namespace(model=protocol["model"]["id"]))
    keys, arrays = load(root, names)
    order, wins, margin, duels = rank(keys, arrays, highlight)
    chosen = [int(k) for k in order[:top]]
    out = root / "showcase"
    out.mkdir(exist_ok=True)
    picks, lines = [], [f"# Showcase candidates: {labels.get(highlight, highlight)} vs {', '.join(n for n in names if n != highlight)}",
                        "", f"Ranked by duels won out of {duels} (comparators × {len(PAPER_METRICS)} metrics), then by "
                        "standardized margin. Full-size images: `<model>/<file>` in this folder's parent.", "",
                        "| Rank | Set | Prompt # | Wins | Margin | Image file | Prompt |", "|---:|---|---:|---:|---:|---|---|"]
    for r, k in enumerate(chosen, 1):
        i, s = keys[k]
        file = image_path(Path("."), i, s).name
        picks.append(dict(rank=r, set=prompts[i][0], prompt_index=i, seed=s, wins=int(wins[k]),
                          margin=float(margin[k]), file=file, prompt=prompts[i][1], scores={n: dict(zip(PAPER_METRICS, arrays[n][k].tolist())) for n in names}))
        lines.append(f"| {r} | {set_label(prompts[i][0])} | {i} | {int(wins[k])}/{duels} | {margin[k]:.2f} | `{file}` | "
                     f"{prompts[i][1][:120].replace('|', '/')} |")
    for start in range(0, len(chosen), per_sheet):
        rows = [keys[k] for k in chosen[start:start + per_sheet]]
        sheet(root, names, labels, rows, prompts, tile, out / f"sheet_{start // per_sheet + 1:02d}.jpg")
    write_json(out / "selection.json", dict(highlight=highlight, names=list(names), duels=duels, picks=picks))
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {len(chosen)} showcase candidates in {out}", flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="evaluation protocol folder, e.g. .../cfg3.5_steps50_res1024")
    parser.add_argument("--names", nargs="+", required=True, help="column order, base first")
    parser.add_argument("--highlight", required=True)
    parser.add_argument("--top", type=int, default=48)
    parser.add_argument("--tile", type=int, default=256)
    args = parser.parse_args()
    run(args.root, args.names, args.highlight, args.top, tile=args.tile)
