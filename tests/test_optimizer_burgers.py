"""The Burgers optimizer comparison is only fair if the arms differ in
nothing but the optimizer, and its cost accounting is only honest if the
closure counts every line-search call. These tests check both on a tiny
problem, plus that the committed log is complete and internally consistent.
"""

import csv
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import optimizer_burgers as ob  # noqa: E402

TINY = dict(ob.QUICK, n_interior=64, width=8, depth=2, n_ic=32, n_bc=16,
            budget=30, warm=10, chunk_iter=3)


def test_same_seed_gives_identical_init_and_loss():
    m1, f1 = ob.build(0, TINY)
    m2, f2 = ob.build(0, TINY)
    assert all(torch.equal(a, b) for a, b in zip(m1.parameters(), m2.parameters()))
    assert torch.equal(f1(), f2())
    m3, _ = ob.build(1, TINY)
    assert not all(torch.equal(a, b)
                   for a, b in zip(m1.parameters(), m3.parameters()))


def test_lbfgs_counts_every_closure_call_and_reaches_the_budget():
    m, f = ob.build(0, TINY)
    used, iters = ob.lbfgs_until(m, f, 25, chunk_iter=3)
    assert used >= 25                  # stops only at or past the budget
    assert used < 25 + 3 * 26          # overshoot bounded by one chunk
    assert iters >= 1


def test_lbfgs_lowers_the_loss():
    m, f = ob.build(2, TINY)
    before = float(f().item())
    ob.lbfgs_until(m, f, 20, chunk_iter=5)
    assert float(f().item()) < before


def test_arms_use_equal_evaluations_and_rows_are_complete():
    torch.set_num_threads(1)
    rows = ob.run_seed(0, TINY)
    adam, hybrid, cold = rows
    assert (adam["arm"], hybrid["arm"], cold["arm"]) == ("adam", "hybrid", "lbfgs")
    assert adam["evals"] == hybrid["evals"] == adam["adam_steps"]
    assert hybrid["adam_steps"] == TINY["warm"]
    assert adam["rel_l2_warm"] == hybrid["rel_l2_warm"]
    # the cold arm: no Adam, never fewer evaluations, overshoot under a chunk
    assert cold["adam_steps"] == 0 and cold["lbfgs_iters"] >= 1
    assert adam["evals"] <= cold["evals"] < adam["evals"] + 3 * 26
    assert cold["rel_l2_warm"] != adam["rel_l2_warm"]   # error at the init
    assert set(adam) == set(cold) == set(ob.FIELDS)
    assert adam["finite"] == hybrid["finite"] == cold["finite"] == 1


def test_run_seed_is_deterministic():
    torch.set_num_threads(1)
    assert ob.run_seed(1, TINY) == ob.run_seed(1, TINY)


def test_committed_log_is_complete_and_has_no_timing():
    with open(ROOT / "logs" / "optimizer_burgers.csv", newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == ob.FIELDS      # no seconds column
        log = list(reader)
    assert len(log) == 3 * len(ob.SEEDS)
    for seed in ob.SEEDS:
        a, h, c = [r for r in log if int(r["seed"]) == seed]
        assert (a["arm"], h["arm"], c["arm"]) == ("adam", "hybrid", "lbfgs")
        assert a["evals"] == h["evals"]            # equal budget, per seed
        assert int(a["evals"]) >= ob.CONFIG["budget"]
        assert int(c["evals"]) >= int(a["evals"])  # cold arm never gets fewer
        assert c["adam_steps"] == "0"
