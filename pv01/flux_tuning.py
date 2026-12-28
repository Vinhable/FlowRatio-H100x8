"""Paired selection and reporting for FLUX.1-dev. Rows are aligned by eval.read_scores."""
import numpy as np

from .protocol import PAPER_METRICS

OPPONENTS = ("base", "sft", "dpo", "pnapo")
STOCK = "flowratio"
CONTROLS = (*OPPONENTS, STOCK)
BOOTSTRAPS = 5000
GATE = dict(min_macro_wr=52., min_metric_wr=47., min_winning_metrics=3, bootstrap=BOOTSTRAPS, seed=731)


def wins(x, y):
    return (x > y) * 100.0 + (x == y) * 50.0


def paired_wins(scores, name):
    """[prompt, opponent, metric] in percent. All five scorers are higher-is-better."""
    ref = np.stack([scores[m] for m in OPPONENTS], axis=1)
    x = scores[name][:, None, :]
    return wins(x, ref)


def profile(scores, name):
    """Dev compares each challenger only against unmodified FlowRatio on identical noise."""
    wr = wins(scores[name], scores[STOCK]).mean(axis=0)
    balanced = 0.75 * wr.mean() + 0.25 * wr.min()
    return dict(balanced=float(balanced), macro=float(wr.mean()),
                by_metric=dict(zip(PAPER_METRICS, wr.tolist())),
                mean_delta=dict(zip(PAPER_METRICS, (scores[name] - scores[STOCK]).mean(axis=0).tolist())))


def screen(scores):
    if set(scores).intersection(OPPONENTS):
        raise ValueError("Dev must contain FlowRatio adapters only")
    profiles = {m: profile(scores, m) for m in scores if m != STOCK}
    # Advance only one challenger. Confirmation data never influence this ranking.
    candidate = min(profiles, key=lambda m: (-profiles[m]["balanced"], -profiles[m]["macro"], m))
    return dict(candidate=candidate, profiles=profiles)


def ci95(rows):
    """Percentile bootstrap. Resample whole prompts, preserving every paired contrast."""
    rng = np.random.default_rng(GATE["seed"])
    n = len(rows)
    means = []
    for start in range(0, BOOTSTRAPS, 100):
        size = min(100, BOOTSTRAPS - start)
        indices = rng.integers(n, size=(size, n))
        counts = np.stack([np.bincount(i, minlength=n) for i in indices])
        means.append(counts @ rows / n)
    return np.quantile(np.concatenate(means), [0.025, 0.975], axis=0).T


def confirm(scores, candidate):
    """Use one independent set and a predeclared rule. Fall back to the stock adapter."""
    if set(scores) != {STOCK, candidate}:
        raise ValueError("Expected stock FlowRatio and one challenger")
    wr = wins(scores[candidate], scores[STOCK])
    by_metric = wr.mean(axis=0)
    per_prompt = wr.mean(axis=1)
    lo, hi = ci95(per_prompt)
    checks = dict(
        macro=per_prompt.mean() >= GATE["min_macro_wr"],
        positive_lower_bound=lo > 50,
        majority=(by_metric > 50).sum() >= GATE["min_winning_metrics"],
        metric_guard=by_metric.min() >= GATE["min_metric_wr"],
    )
    return dict(candidate=candidate, selected=candidate if all(checks.values()) else STOCK,
                macro_wr=float(per_prompt.mean()), ci95=[float(lo), float(hi)],
                checks={k: bool(v) for k, v in checks.items()}, profile=profile(scores, candidate))


def test_report(scores, selected):
    """One row per prompt at seed 0, one benchmark at a time."""
    wr, old = (paired_wins(scores, name) for name in (selected, STOCK))
    delta = wr - old
    n, k, m = wr.shape
    raw = np.column_stack((wr.reshape(n, -1), delta.reshape(n, -1), delta.mean(axis=(1, 2))))
    bounds = ci95(raw)
    return dict(n=n, selected=selected, metrics=list(PAPER_METRICS),
                means={name: x.mean(axis=0).tolist() for name, x in scores.items()},
                wr=dict(zip(OPPONENTS, wr.mean(axis=0).tolist())),
                wr_ci95=dict(zip(OPPONENTS, bounds[:k*m].reshape(k, m, 2).tolist())),
                stock_wr=dict(zip(OPPONENTS, old.mean(axis=0).tolist())),
                delta_pp=dict(zip(OPPONENTS, delta.mean(axis=0).tolist())),
                delta_ci95_pp=dict(zip(OPPONENTS, bounds[k*m:-1].reshape(k, m, 2).tolist())),
                macro_gain_pp=float(delta.mean()), macro_ci95_pp=bounds[-1].tolist())


def markdown(reports):
    lines = ["# FLUX.1-dev · FlowRatio tuning", "",
             "Means use raw scorer units. WR counts ties as half a win. Brackets give pointwise "
             "95% paired prompt bootstrap intervals. Changes are relative to stock FlowRatio.", ""]
    for tag, r in reports.items():
        name = r["selected"]
        lo, hi = r["macro_ci95_pp"]
        lines += [f"## {tag} · {r['n']} prompts · {name}", "",
                  f"Macro WR change = {r['macro_gain_pp']:+.2f} pp [{lo:+.2f}, {hi:+.2f}].", ""]
        for field, label in (("means", "Mean"), ("wr", "WR (%) vs"), ("delta_pp", "WR change (pp) vs")):
            lines += [f"| {label} | " + " | ".join(r["metrics"]) + " |", "|---|" + "---:|" * len(r["metrics"])]
            for method, values in r[field].items():
                if field == "means":
                    cells = [f"{x:.6f}" for x in values]
                else:
                    ci = r["wr_ci95" if field == "wr" else "delta_ci95_pp"][method]
                    cells = [f"{x:.2f} [{l:.2f}, {h:.2f}]" for x, (l, h) in zip(values, ci)]
                lines.append(f"| {method} | " + " | ".join(cells) + " |")
            lines.append("")
    return "\n".join(lines)
