"""Levenberg-Marquardt: a second-order optimizer for least-squares PINN losses.

A PINN loss with fixed collocation points is a nonlinear least-squares problem,
L(theta) = ||r(theta)||^2, where r stacks every PDE, initial and boundary
residual, each scaled by one over the square root of how many there are. Adam
and L-BFGS see only the gradient 2 J^T r. Gauss-Newton uses the Jacobian J
itself: it linearizes r, not L, and solves for the step that minimizes the
linearized loss. Levenberg-Marquardt damps that step,

    delta = -(J^T J + lam I)^{-1} J^T r                      (p x p system)
          = -J^T (J J^T + lam I)^{-1} r                      (m x m system),

the second line by the push-through identity. ``lm_step`` solves whichever
system is smaller, so it costs min(m, p)^3 / 3 for the Cholesky plus
m p min(m, p) for the product: this is a method for networks with a few
thousand parameters, not a general replacement for Adam.

``lam`` is adapted from the gain ratio (the actual decrease of the loss over the
decrease the linear model predicted): a step that raises the loss is refused
and retried with more damping, so the loss never goes up.

Derivation: ``theory/derivations.md`` Sec. 7. ``tests/test_gauss_newton.py``
checks the two forms of the step against each other and against a closed form.
"""

from __future__ import annotations

import math
from typing import Callable

import torch

LAM_MIN = 1e-14


def lm_step(J: torch.Tensor, r: torch.Tensor, lam: float) -> torch.Tensor | None:
    """The damped step for residuals ``r`` (m,) and Jacobian ``J`` (m, p).

    Returns None when the damped matrix is not numerically positive definite,
    which the caller treats like a refused step (raise ``lam`` and retry).
    """
    m, p = J.shape
    dual = m < p
    A = J @ J.T if dual else J.T @ J
    A.diagonal().add_(lam)
    C, info = torch.linalg.cholesky_ex(A)
    if int(info) != 0:
        return None
    if dual:
        return -(J.T @ torch.cholesky_solve(r[:, None], C)[:, 0])
    return -torch.cholesky_solve((J.T @ r)[:, None], C)[:, 0]


def levenberg_marquardt(
    residual: Callable[[torch.Tensor], torch.Tensor],
    jacobian: Callable[[torch.Tensor], torch.Tensor],
    theta: torch.Tensor,
    steps: int,
    *,
    lam: float = 1e-2,
    max_tries: int = 12,
    callback: Callable[[int, torch.Tensor, float], None] | None = None,
) -> tuple[torch.Tensor, dict]:
    """Minimize ||residual(theta)||^2 from ``theta`` (a flat vector).

    Runs at most ``steps`` accepted steps, one Jacobian each. Stops early when
    ``max_tries`` dampings in a row fail to lower the loss. ``callback(k, theta,
    loss)`` is called at k = 0 and after every accepted step. Returns the final
    vector and a dict with ``loss``, ``steps``, ``residual_evals`` and ``lam``.
    Use float64: J^T J squares the conditioning of J.
    """
    r = residual(theta)
    loss = float(r @ r)
    evals, done = 1, 0
    if callback:
        callback(0, theta, loss)
    for k in range(1, steps + 1):
        J = jacobian(theta)
        for _ in range(max_tries):
            delta = lm_step(J, r, lam)
            if delta is not None:
                r_new = residual(theta + delta)
                evals += 1
                new = float(r_new @ r_new)
                if math.isfinite(new) and new < loss:
                    break
            lam *= 4.0
        else:
            break
        lin = r + J @ delta
        predicted = loss - float(lin @ lin)
        # At convergence both decreases are rounding error and the predicted one
        # can be 0 or negative; the ratio says nothing then, so lam is kept.
        gain = (loss - new) / predicted if predicted > 0 else 0.5
        theta, r, loss, done = theta + delta, r_new, new, k
        if gain > 0.75:
            lam = max(lam / 3.0, LAM_MIN)
        elif gain < 0.25:
            lam *= 2.0
        del J, lin          # J is the big one: free it before the next is built
        if callback:
            callback(k, theta, loss)
    return theta, {"loss": loss, "steps": done, "residual_evals": evals, "lam": lam}
