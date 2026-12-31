"""Levenberg-Marquardt, checked where the answer is known, and the per-point
residual and Jacobian of ``experiments/second_order.py`` checked against the
repo's own autograd derivatives and finite differences.
"""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import optimizer_burgers as ob  # noqa: E402
import second_order as so  # noqa: E402
from burgers import burgers_residual, rel_l2_error  # noqa: E402
from pinn.gauss_newton import levenberg_marquardt, lm_step  # noqa: E402

TINY = dict(so.QUICK, n_ic=12, n_bc=6, n_fresh=50)


def _rand(*shape, seed=0):
    return torch.randn(*shape, dtype=torch.float64,
                       generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("m,p", [(7, 15), (15, 7), (9, 9)])
def test_step_solves_the_damped_normal_equations(m, p):
    """Whichever system is solved, delta satisfies (J^T J + lam I) d = -J^T r."""
    J, r, lam = _rand(m, p), _rand(m, seed=1), 0.3
    d = lm_step(J, r, lam)
    lhs = J.T @ (J @ d) + lam * d
    assert torch.allclose(lhs, -(J.T @ r), atol=1e-12)


def test_step_limits():
    """lam -> 0 is Gauss-Newton (min-norm if underdetermined); a large lam is
    a short gradient step."""
    J, r = _rand(6, 14), _rand(6, seed=1)
    assert torch.allclose(lm_step(J, r, 1e-12), -torch.linalg.pinv(J) @ r, atol=1e-8)
    big = 1e9
    assert torch.allclose(lm_step(J, r, big) * big, -(J.T @ r), rtol=1e-6)


def test_step_reports_a_matrix_it_cannot_factor():
    J = torch.zeros(3, 5, dtype=torch.float64)
    assert lm_step(J, torch.ones(3, dtype=torch.float64), 0.0) is None


def test_linear_problem_reaches_the_least_squares_solution():
    A, b = _rand(20, 5), _rand(20, seed=1)
    x, info = levenberg_marquardt(lambda t: A @ t - b, lambda t: A,
                                  torch.zeros(5, dtype=torch.float64), 30)
    best = torch.linalg.lstsq(A, b[:, None]).solution[:, 0]
    assert torch.allclose(x, best, atol=1e-7)
    assert info["loss"] == pytest.approx(float(((A @ best - b) ** 2).sum()))


def test_rosenbrock_converges_and_the_loss_never_rises():
    def res(t):
        return torch.stack([10 * (t[1] - t[0] ** 2), 1 - t[0]])

    def jac(t):
        return torch.tensor([[-20 * float(t[0]), 10.0], [-1.0, 0.0]],
                            dtype=torch.float64)

    seen = []
    x, info = levenberg_marquardt(
        res, jac, torch.tensor([-1.2, 1.0], dtype=torch.float64), 100,
        callback=lambda k, t, loss: seen.append((k, loss)))
    assert torch.allclose(x, torch.ones(2, dtype=torch.float64), atol=1e-6)
    assert [k for k, _ in seen] == list(range(info["steps"] + 1))
    assert all(b < a for (_, a), (_, b) in zip(seen, seen[1:]))
    assert info["loss"] == seen[-1][1]
    assert info["residual_evals"] > info["steps"]    # some steps were refused


def test_stops_when_no_damping_helps():
    """At an exact minimum nothing lowers the loss: zero steps, same point."""
    J = torch.eye(3, dtype=torch.float64)
    x0 = torch.zeros(3, dtype=torch.float64)
    x, info = levenberg_marquardt(lambda t: t, lambda t: J, x0, 10)
    assert info["steps"] == 0 and torch.equal(x, x0)


def test_a_predicted_decrease_of_zero_is_not_a_division_by_zero():
    """At convergence the loss can still drop by a rounding error when the
    linear model's predicted decrease rounds to exactly 0 (torch 2.16 on Linux
    did this on the linear problem above). Forced here with a Jacobian too
    small to move the linearized residual."""
    x, info = levenberg_marquardt(
        lambda t: torch.where(t == 0, 1.0, 0.5).double(),
        lambda t: torch.full((1, 1), 1e-20, dtype=torch.float64),
        torch.zeros(1, dtype=torch.float64), 5)
    assert info["steps"] == 1 and info["loss"] == 0.25


# -- the Burgers problem -----------------------------------------------------

@pytest.fixture(scope="module")
def prob():
    return so.Problem(0, 30, TINY)


def test_pointwise_residual_matches_the_repo_derivatives(prob):
    pts = prob.interior.clone().requires_grad_(True)
    want = burgers_residual(prob.model(pts), pts)[:, 0].detach()
    got = torch.func.vmap(lambda z: prob.pde(prob.theta0, z))(prob.interior)
    assert torch.allclose(got.detach(), want, rtol=1e-10, atol=1e-13)


def test_residual_squares_to_the_training_loss(prob):
    r = prob.residual(prob.theta0)
    assert len(r) == 30 + TINY["n_ic"] + 2 * TINY["n_bc"]
    assert float(r @ r) == pytest.approx(prob.autograd_loss().item(), rel=1e-12)


def test_jacobian_matches_central_differences_and_the_autograd_gradient(prob):
    J, th = prob.jacobian(prob.theta0), prob.theta0
    v = _rand(len(th), seed=3)
    h = 1e-6
    fd = (prob.residual(th + h * v) - prob.residual(th - h * v)) / (2 * h)
    assert torch.allclose(J @ v, fd, rtol=1e-6, atol=1e-8)
    g = torch.autograd.grad(prob.autograd_loss(), list(prob.model.parameters()))
    g = torch.cat([x.ravel() for x in g])
    assert torch.allclose(2 * J.T @ prob.residual(th), g, rtol=1e-9, atol=1e-12)


def test_the_problem_is_section_18s(prob):
    """Same init and, at the same count, the same collocation, IC and BC sets,
    so the two sections' losses at the init agree to float32."""
    cfg = dict(ob.CONFIG, n_interior=30, width=TINY["width"], depth=TINY["depth"],
               n_ic=TINY["n_ic"], n_bc=TINY["n_bc"])
    model, loss_fn = ob.build(0, cfg)
    theirs = torch.cat([p.detach().ravel() for p in model.parameters()])
    assert torch.equal(prob.theta0, theirs.double())
    assert prob.autograd_loss().item() == pytest.approx(loss_fn().item(), rel=1e-5)
    assert prob.rel_l2(prob.theta0) == pytest.approx(rel_l2_error(model), rel=1e-5)


def test_fresh_points_are_not_training_points(prob):
    assert len(prob.fresh) == TINY["n_fresh"]
    assert not set(prob.fresh[:, 0].tolist()) & set(prob.interior[:, 0].tolist())


def test_cells_are_deterministic_and_complete():
    for arm in ("lm", "lbfgs"):
        rows, _ = so.run_cell((1, arm, 30, TINY))
        again, _ = so.run_cell((1, arm, 30, TINY))
        assert rows == again
        assert all(set(r) == set(so.FIELDS) for r in rows)
        assert float(rows[-1]["loss"]) < float(rows[0]["loss"])
        assert rows[0]["step"] == 0


def test_committed_log_is_complete_and_has_no_timing():
    tr = so.traces(so.load())
    assert set(tr) == {(a, n, s) for a, n in so.CONFIG["cells"] for s in so.SEEDS}
    assert set(so.load()[0]) == set(so.FIELDS)
    for (arm, n, _), t in tr.items():
        assert int(t[-1]["equations"]) == n + 512 and int(t[-1]["params"]) == 3297
        if arm == "lm":
            assert int(t[-1]["step"]) == so.CONFIG["steps"]
        else:
            assert int(t[-1]["step"]) >= so.CONFIG["evals"]
