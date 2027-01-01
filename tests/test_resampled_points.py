"""Sec. 20's experiment: the redraw schedule, and its match to Secs. 18 and 19."""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import resampled_points as rp  # noqa: E402
import second_order as so  # noqa: E402

TINY = dict(rp.QUICK, n_ic=12, n_bc=6, n_fresh=50)


def _run(redraw, steps=6, seed=0, n=30):
    """(interior set at each accepted step, losses, final theta)"""
    prob = so.Problem(seed, n, TINY)
    sets, losses = [], []

    def callback(k, theta, loss):
        assert k == len(losses)         # the init, then every step exactly once
        r = prob.residual(theta)        # and the loss is on the current set
        assert float(r @ r) == pytest.approx(loss, rel=1e-12)
        sets.append(prob.interior.clone())
        losses.append(loss)

    theta, done = rp.lm_redrawn(prob, seed, steps, redraw, callback)
    assert done == len(losses) - 1
    return sets, losses, theta


@pytest.mark.parametrize("redraw,want", [(0, 1), (1, 6), (2, 3), (4, 2)])
def test_points_change_exactly_on_schedule(redraw, want):
    sets, losses, _ = _run(redraw)
    assert len(losses) == 7
    changes = [k for k in range(1, 7) if not torch.equal(sets[k], sets[k - 1])]
    # the set is replaced after every ``redraw`` steps, so step k is the first
    # one on a new set when k - 1 is a multiple of redraw
    assert changes == [k for k in range(2, 7) if redraw and (k - 1) % redraw == 0]
    assert len({tuple(s[:, 0].tolist()) for s in sets}) == want


def test_redrawn_sets_are_not_the_fresh_or_the_first_points():
    prob = so.Problem(0, 30, TINY)
    sets, _, _ = _run(1)
    assert torch.equal(sets[0], prob.interior)          # Sec. 19's own set first
    seen = set(torch.cat(sets[2:])[:, 0].tolist())
    assert not seen & set(prob.fresh[:, 0].tolist())
    assert not seen & set(prob.interior[:, 0].tolist())


def test_never_redrawing_is_section_19s_run():
    _, losses, theta = _run(0)
    prob = so.Problem(0, 30, TINY)
    want, info = so.levenberg_marquardt(prob.residual, prob.jacobian, prob.theta0, 6)
    assert torch.equal(theta, want) and losses[-1] == info["loss"]


def test_only_the_damping_carries_over(monkeypatch):
    """Each block starts from the damping and the weights the last one ended on."""
    real, calls = rp.levenberg_marquardt, []

    def spy(residual, jacobian, theta, steps, *, lam, callback):
        out, info = real(residual, jacobian, theta, steps, lam=lam, callback=callback)
        calls.append((theta, lam, steps, out, info["lam"]))
        return out, info

    monkeypatch.setattr(rp, "levenberg_marquardt", spy)
    _run(4, steps=10)
    assert [c[2] for c in calls] == [4, 4, 2]
    assert calls[0][1] == 1e-2
    for before, after in zip(calls, calls[1:]):
        assert after[0] is before[3] and after[1] == before[4] != 1e-2


def test_cells_are_deterministic_and_complete():
    for arm, redraw in (("lm", 1), ("hybrid", 0)):
        rows, _ = rp.run_cell((1, arm, 30, redraw, TINY))
        again, _ = rp.run_cell((1, arm, 30, redraw, TINY))
        assert rows == again
        assert all(set(r) == set(rp.FIELDS) for r in rows)
        assert rows[0]["step"] == 0


def test_committed_log_is_complete_and_continues_section_19():
    tr = rp.traces(rp.load())
    assert set(tr) == {(*cell, s) for cell in rp.CELLS for s in rp.SEEDS}
    assert set(rp.load()[0]) == set(rp.FIELDS)
    for (arm, _, _, _), t in tr.items():
        last = int(t[-1]["step"])
        assert last == 400 if arm == "lm" else last >= rp.CONFIG["evals"]
    # the fixed arm's first 100 steps are Sec. 19's run, digit for digit
    old = so.traces(so.load())
    for s in rp.SEEDS:
        ours = {r["step"]: r for r in tr["lm", 2000, 0, s]}
        for r in old["lm", 2000, s]:
            if r["step"] in ours:
                assert all(r[k] == ours[r["step"]][k]
                           for k in ("loss", "pde_train", "pde_fresh", "rel_l2"))
