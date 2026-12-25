"""CPU tests: seed -> noise determinism, unique seeds, prompt cleaning and diversity selection."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pv01.noise import image_seed, make_noise, make_noise_batch, noise_sum  # noqa: E402
from pv01.prompts import clean, embed_fake, jaccard, kmeans_cosine, select_diverse, words  # noqa: E402


def test_noise_is_deterministic_and_rounded():
    a, b = make_noise(123, (16, 8, 8)), make_noise(123, (16, 8, 8))
    assert a.dtype == torch.bfloat16 and torch.equal(a, b) and noise_sum(a) == noise_sum(b)
    assert not torch.equal(a, make_noise(124, (16, 8, 8)))
    assert torch.equal(make_noise_batch([5, 6], (16, 8, 8))[1], make_noise(6, (16, 8, 8)))
    f = make_noise(7, (16, 64, 64)).float()
    assert abs(float(f.mean())) < 0.02 and abs(float(f.std()) - 1) < 0.02


def test_seeds_unique():
    seeds = {image_seed(0, i, k, 4) for i in range(5000) for k in range(4)}
    assert len(seeds) == 20000
    assert image_seed(1, 0, 0, 2) != image_seed(0, 0, 0, 2)


def test_clean_and_exclude():
    ps = ["A cat on a mat", "a  cat on a MAT", "dog", "a red car at night", "blue sky over hills"]
    out = clean(ps, exclude={"blue sky over hills"})
    assert out == ["A cat on a mat", "a red car at night"]


def test_select_diverse_respects_thresholds():
    base = ["a cat sitting on a red sofa", "portrait of an old fisherman", "castle on a hill at sunset",
            "cyberpunk city street in the rain", "bowl of ramen with egg", "astronaut riding a horse on mars"]
    prompts = []
    for b in base:
        prompts += [b, b + " highly detailed", b + " 4k", b + " trending on artstation", b + " by greg"]
    prompts += [f"unique prompt number {i} about {w}" for i, w in enumerate(["trees", "rivers", "cars", "boats"] * 5)]
    emb = embed_fake(prompts)
    lab = kmeans_cosine(emb, 4, seed=0)
    keep, labels = select_diverse(prompts, emb, lab, per_cluster=50, n_target=100, jac_thr=0.6, cos_thr=0.95)
    W = [words(prompts[i]) for i in keep]
    for x in range(len(keep)):
        for y in range(x + 1, len(keep)):
            if labels[keep[x]] == labels[keep[y]]:
                assert jaccard(W[x], W[y]) <= 0.6
                assert float(emb[keep[x]] @ emb[keep[y]]) <= 0.95 + 1e-6
    assert len(keep) < len(prompts) and len(set(keep)) == len(keep)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
