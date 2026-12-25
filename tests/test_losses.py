"""CPU unit tests of the loss identities.   python tests/test_losses.py"""
import math
import os
import sys
from unittest import TestCase

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pv01.losses import (alpha_for_pair_kl, auto_tau, bridge_noise, dmean, ell, fr_margin, fr_objective,  # noqa: E402
                         pair_kl, pnapo_f, pnapo_g, pnapo_loss, sample_t, sample_t_strat, soft_labels,
                         v01_loss, v01_margin)

torch.manual_seed(0)
B, C, H = 5, 4, 6
rnd = lambda: torch.randn(B, C, H, H, dtype=torch.float64)


def test_pnapo_margin_is_v01_margin_plus_free_term():
    vtw, vrw, vtl, vrl, vbw, vbl = (rnd() for _ in range(6))
    beta = 7.0
    _, d = pnapo_loss(vtw, vrw, vtl, vrl, vbw, vbl, torch.full((B,), beta, dtype=torch.float64))
    free = -beta * (dmean((vtw - vrw) ** 2) - dmean((vtl - vrl) ** 2))
    assert torch.allclose(d["margin"], v01_margin(vtw, vrw, vtl, vrl, vbw, vbl, beta) + free)


def test_same_gradient_at_reference():
    """At theta = ref: grad of PNAPO (fixed beta) == grad of v0.1 (p = 1)."""
    vrw, vrl, vbw, vbl = rnd(), rnd(), rnd(), rnd()
    beta = 3.0
    g = []
    for kind in ("pnapo", "v01"):
        vtw, vtl = vrw.clone().requires_grad_(True), vrl.clone().requires_grad_(True)
        if kind == "pnapo":
            loss, _ = pnapo_loss(vtw, vrw, vtl, vrl, vbw, vbl, torch.full((B,), beta, dtype=torch.float64))
        else:
            loss, _ = v01_loss(vtw, vrw, vtl, vrl, vbw, vbl, beta, torch.ones(B, dtype=torch.float64))
        loss.sum().backward()
        g.append((vtw.grad, vtl.grad))
    assert torch.allclose(g[0][0], g[1][0]) and torch.allclose(g[0][1], g[1][1])


def test_free_margin_is_exploitable_by_pnapo_only():
    """An edit of the loser orthogonal to its residual g^l raises PNAPO's margin by beta |D^l|^2 (likelihood
    displacement of the loser) and leaves the v0.1 margin unchanged."""
    vrw, vrl, vbw, vbl = rnd(), rnd(), rnd(), rnd()
    gl = vbl - vrl
    r = rnd()
    r = r - (dmean(r * gl) / dmean(gl * gl)).view(-1, 1, 1, 1) * gl            # <r, g^l> = 0 per sample
    beta = 2.0
    for scale in (0.0, 1.0, 3.0):
        vtl = vrl + scale * r
        _, d = pnapo_loss(vrw, vrw, vtl, vrl, vbw, vbl, torch.full((B,), beta, dtype=torch.float64))
        m01 = v01_margin(vrw, vrw, vtl, vrl, vbw, vbl, beta)
        assert torch.allclose(d["margin"], beta * scale**2 * dmean(r * r), atol=1e-9)
        assert torch.allclose(m01, torch.zeros(B, dtype=torch.float64), atol=1e-9)


def test_bridge_limits():
    xT, xi = rnd(), rnd()
    assert torch.equal(bridge_noise(xT, 1.0, xi), xT)
    assert torch.allclose(bridge_noise(xT, 0.0, xi), xi)
    big_T, big_xi = torch.randn(200000), torch.randn(200000)
    e = bridge_noise(big_T, 0.6, big_xi)
    assert abs(float(e.var()) - 1) < 0.02 and abs(float((e * big_T).mean()) - 0.6) < 0.02


def test_dynamic_beta_schedule():
    assert float(pnapo_f(torch.tensor(0.0))) == 0.0 and float(pnapo_f(torch.tensor(20.0))) > 0.999
    n1, n2 = 1000, 2000
    vals = [pnapo_g(n, n1, n2) for n in range(0, 3001, 50)]
    assert pnapo_g(n1, n1, n2) == 1.0 and abs(pnapo_g(n2, n1, n2) - 0.5) < 1e-12 and pnapo_g(5000, n1, n2) == 0.5
    assert all(x >= y for x, y in zip(vals, vals[1:]))
    assert abs(pnapo_g(1500, n1, n2) - (0.5 + 0.5 * math.cos(math.pi / 4))) < 1e-12


def test_soft_label_minimiser_is_logit_p():
    m = torch.linspace(-6, 6, 120001, dtype=torch.float64)
    for p in (0.6, 0.8, 0.95):
        for h in ("logistic", "sba"):
            obj = p * ell(m, h) + (1 - p) * ell(-m, h)
            assert abs(float(m[obj.argmin()]) - math.log(p / (1 - p))) < 1e-3, (p, h)


def test_auto_tau_and_soft_labels():
    dr = torch.rand(1001).double() * 3
    tau = auto_tau(dr.numpy(), 0.8)
    assert abs(float(soft_labels(dr, tau).median()) - 0.8) < 1e-9


def test_sample_t():
    g = torch.Generator().manual_seed(0)
    t = sample_t(10000, "uniform", g, t_min=1e-3)
    assert float(t.min()) >= 1e-3 and float(t.max()) <= 1.0 and abs(float(t.mean()) - 0.5) < 0.02
    grid = [1.0, 0.8, 0.5, 0.2, 0.05]
    t = sample_t(1000, "grid", g, grid=grid, t_min=0.1)
    allowed = set(torch.tensor([1.0, 0.8, 0.5, 0.2]).tolist())               # float32 grid values
    assert set(t.tolist()) <= allowed and len(set(t.tolist())) == 4


def test_fr_margin_endpoints_and_weighting():
    vtw, vrw, vtl, vrl, vbw, vbl = (rnd() for _ in range(6))
    args = (vtw, vrw, vtl, vrl, vbw, vbl)
    beta = torch.linspace(1.0, 2.0, B, dtype=torch.float64)
    weight = torch.linspace(0.2, 5.0, B, dtype=torch.float64)
    m0, terms = fr_margin(*args, beta, lam=0, weight=weight)
    m1, _ = fr_margin(*args, beta, lam=1, weight=weight)
    mid, _ = fr_margin(*args, beta, lam=0.5, weight=weight)
    hard_loss, pnapo = pnapo_loss(*args, beta * weight)
    torch.testing.assert_close(m0, v01_margin(*args, beta * weight))
    torch.testing.assert_close(m1, pnapo["margin"])
    torch.testing.assert_close(mid, (m0 + m1) / 2)
    torch.testing.assert_close(terms["lin"], m0)
    torch.testing.assert_close(terms["quad"], m1 - m0)
    torch.testing.assert_close(fr_objective(m1[None], torch.full_like(m1, math.inf)), hard_loss)

    swapped, _ = fr_margin(vtl, vrl, vtw, vrw, vbl, vbw, beta, lam=0.5, weight=weight)
    torch.testing.assert_close(swapped, -mid)


def test_fr_margin_orthogonal_loser_edit_sign():
    ref = torch.zeros((1, 2), dtype=torch.float64)
    loser = torch.tensor([[0.0, 3.0]], dtype=torch.float64)
    target = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    margin, terms = fr_margin(ref, ref, loser, ref, target, target, beta=4.0, lam=0.5, weight=0.25)
    assert terms["lin"].item() == 0.0
    assert terms["quad"].item() == 4.5
    assert margin.item() == 2.25


def test_fr_same_initial_gradient_for_phase1a_endpoints():
    vrw, vrl, vbw, vbl = (rnd() for _ in range(4))
    dr = torch.linspace(0.0, 4.0, B, dtype=torch.float64)
    gradients = []
    for lam in (0.0, 1.0):
        for dyn in (False, True):
            vw = vrw.clone().requires_grad_()
            vl = vrl.clone().requires_grad_()
            beta = 7.0 * pnapo_f(dr) if dyn else 7.0
            target = torch.full_like(dr, math.inf) if dyn else dr
            margin, _ = fr_margin(vw, vrw, vl, vrl, vbw, vbl, beta, lam=lam)
            gradients.append(torch.autograd.grad(fr_objective(margin[None], target).sum(), (vw, vl)))
    for winner, loser in gradients[1:]:
        torch.testing.assert_close(winner, gradients[0][0])
        torch.testing.assert_close(loser, gradients[0][1])


def test_fr_objective_aggregates_over_time_not_pairs():
    margin = torch.tensor([[-2.0, 5.0], [4.0, -1.0]], dtype=torch.float64)
    target = torch.tensor([0.5, 2.0], dtype=torch.float64)
    per_t = fr_objective(margin, target, "sq", "per_t")
    traj = fr_objective(margin, target, "sq", "traj")
    torch.testing.assert_close(traj, (margin.mean(0) - target).square() / 8)
    torch.testing.assert_close(per_t - traj, margin.var(dim=0, correction=0) / 8)
    soft_labels_at_target = torch.sigmoid(target).expand_as(margin)
    logistic_per_t = torch.nn.functional.binary_cross_entropy_with_logits(
        margin, soft_labels_at_target, reduction="none"
    ).mean(dim=0)
    torch.testing.assert_close(fr_objective(margin, target), logistic_per_t)
    assert torch.all(fr_objective(margin, target, agg="traj") < logistic_per_t)
    for loss in ("logistic", "sq", "sba"):
        torch.testing.assert_close(fr_objective(margin[:1], target, loss, "per_t"),
                                   fr_objective(margin[:1], target, loss, "traj"))


def test_fr_objective_target_stationarity_and_scales():
    target = torch.tensor([-1.25, 0.0, 3.0], dtype=torch.float64)
    matched = target.unsqueeze(0).clone().requires_grad_()
    at_zero = torch.zeros_like(matched, requires_grad=True)
    for loss in ("logistic", "sq", "sba"):
        derivative, = torch.autograd.grad(fr_objective(matched, target, loss).sum(), matched)
        torch.testing.assert_close(derivative, torch.zeros_like(derivative))
    for loss in ("logistic", "sq"):
        derivative, = torch.autograd.grad(fr_objective(at_zero, target, loss).sum(), at_zero, create_graph=True)
        curvature, = torch.autograd.grad(derivative.sum(), at_zero)
        torch.testing.assert_close(curvature, torch.full_like(curvature, 0.25))
    logistic, = torch.autograd.grad(fr_objective(at_zero, target, "logistic").sum(), at_zero)
    sba, = torch.autograd.grad(fr_objective(at_zero, target, "sba", sba_s=4).sum(), at_zero)
    torch.testing.assert_close(sba, logistic)


def test_pair_kl_calibration_and_limits():
    p = 0.8
    target = math.log(2) + p * math.log(p) + (1 - p) * math.log1p(-p)
    assert math.isclose(pair_kl([math.log(4)], 1), target, abs_tol=1e-14)
    assert pair_kl([0.0, 3.0], math.inf) == 0.0
    assert math.isclose(pair_kl([0.0, 3.0], 1e-300), math.log(2) / 2)
    for scale in (1e-280, 1.0, 1e280):
        gaps = torch.tensor([0.0, 0.2, 0.5, 1.0, 3.0], dtype=torch.float64) * scale
        alpha_02 = alpha_for_pair_kl(gaps, 0.2)
        alpha_035 = alpha_for_pair_kl(gaps, 0.35)
        assert alpha_02 > alpha_035
        assert math.isclose(pair_kl(gaps, alpha_02), 0.2, abs_tol=1e-12)
        assert math.isclose(pair_kl(gaps, alpha_035), 0.35, abs_tol=1e-12)
    assert math.isclose(pair_kl([1e-10], 1), 1e-20 / 8, rel_tol=1e-12)
    case = TestCase()
    with case.assertRaisesRegex(ValueError, "strictly between"):
        alpha_for_pair_kl([0.0, 2.0], 0.5)
    with case.assertRaisesRegex(ValueError, "strictly between"):
        alpha_for_pair_kl([0.0, 0.0], 0.1)
    with case.assertRaisesRegex(ValueError, "nonempty, finite"):
        pair_kl([math.inf], 1)


def test_sample_t_strat():
    t_min = 0.1
    seed = 809
    times = sample_t_strat(64, 4, torch.Generator().manual_seed(seed), t_min=t_min)
    assert times.shape == (4, 64)
    bounds = torch.linspace(t_min, 1.0, 5)
    assert torch.all(times >= bounds[:-1, None])
    assert torch.all(times <= bounds[1:, None])
    expected = sample_t(64, generator=torch.Generator().manual_seed(seed), t_min=t_min)
    assert torch.equal(sample_t_strat(64, 1, torch.Generator().manual_seed(seed), t_min=t_min)[0], expected)


def test_sample_t_strat_grid_preserves_step_probabilities():
    grid = torch.tensor([1.0, 0.97, 0.8, 0.6, 0.2])
    times = sample_t_strat(20000, 2, torch.Generator().manual_seed(83), grid=grid)
    assert times.shape == (2, 20000)
    assert torch.isin(times[0], grid[:3]).all()
    assert torch.isin(times[1], grid[2:]).all()
    frequencies = (times.flatten()[:, None] == grid).float().mean(dim=0)
    torch.testing.assert_close(frequencies, torch.full_like(grid, 0.2), atol=0.01, rtol=0)
    with TestCase().assertRaisesRegex(ValueError, "no eligible"):
        sample_t_strat(4, 2, grid=[0.0])


def test_v03_shared_tracked_and_fresh_endpoints():
    from pv01.losses import shared_start_noises

    xw = torch.arange(4.0).reshape(4, 1)
    xl = xw + 10
    t = torch.tensor([0.2, 0.6, 0.8, 1.0])
    choice = torch.tensor([True, False, True, False])
    ew, el, shared, cross_w, cross_l = shared_start_noises(xw, xl, t, 0.6, "row", choose_w=choice)
    assert shared.tolist() == [False, True, True, True]
    assert cross_w.tolist() == [False, True, False, True]
    assert cross_l.tolist() == [False, False, True, False]
    assert ew.flatten().tolist() == [0, 11, 2, 13]
    assert el.flatten().tolist() == [10, 11, 2, 13]
    xi = xw + 20
    ew, el, shared, cross_w, cross_l = shared_start_noises(xw, xl, t, 0.6, "fresh", fresh=xi)
    assert ew.flatten().tolist() == [0, 21, 22, 23]
    assert el.flatten().tolist() == [10, 21, 22, 23]
    assert torch.equal(shared, cross_w) and torch.equal(shared, cross_l)
    ew, el, shared, *_ = shared_start_noises(xw, xl, t, 1.0, "row")
    assert torch.equal(ew, xw) and torch.equal(el, xl) and not shared.any()


def test_v03_common_start_at_t1_cancels_residual_and_quadratic():
    from pv01.losses import fr_margin

    xw, xl, noise, edit, reference = (rnd() for _ in range(5))
    velocity_w, velocity_l = noise - xw, noise - xl
    expected = 2.0 * dmean((xl - xw) * edit)
    for ref in (reference, reference * 3):
        for lam in (0.0, 0.5, 1.0):
            margin, parts = fr_margin(ref + edit, ref, ref + edit, ref, velocity_w, velocity_l, 1.0, lam)
            assert torch.allclose(margin, expected, atol=1e-12)
            assert torch.count_nonzero(parts["quad"]) == 0


def test_v03_weights_apply_to_each_chord_before_subtraction():
    from pv01.losses import fr_margin

    vtw, vrw, vtl, vrl, vbw, vbl = (rnd() for _ in range(6))
    ww, wl, beta, lam = 0.31, 1.4, 7.0, 0.6
    dw, dl = vtw - vrw, vtl - vrl
    sw = 2 * dmean((vbw - vrw) * dw) - lam * dmean(dw.square())
    sl = 2 * dmean((vbl - vrl) * dl) - lam * dmean(dl.square())
    weighted, _ = fr_margin(vtw, vrw, vtl, vrl, vbw, vbl, beta, lam, (ww, wl))
    assert torch.allclose(weighted, beta * (ww * sw - wl * sl), atol=1e-12)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
