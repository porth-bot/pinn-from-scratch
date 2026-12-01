"""Optimizer study, second problem: Adam, Adam-then-L-BFGS and L-BFGS on Burgers.

Sec. 4 compared Adam and L-BFGS on the heat equation with ONE seed, and its own
caveat says the hybrid's real value is on stiffer losses (the Burgers shock)
"where L-BFGS from a cold init can stall". That sentence was never measured.
This script measures it: the Burgers problem of Sec. 2 (Cole-Hopf truth, so the
error is against truth), three seeds, three arms at an *equal evaluation budget*.

  adam    Adam for N steps.
  hybrid  Adam for WARM steps, then torch L-BFGS (strong-Wolfe line search)
          until it has used N loss-and-gradient evaluations in total.
  lbfgs   torch L-BFGS from the init (a cold start), same settings, until it
          has used the hybrid's evaluation count.

The currency is loss-and-gradient evaluations (one forward+backward over the
collocation set), the same axis as Sec. 4: Adam spends exactly one per step,
L-BFGS's closure is called several times per iteration by the line search and
every call is counted. L-BFGS is run in short chunks and stops at the first
chunk boundary at or past the budget, so it can overshoot by a few evaluations.
To keep the arms exactly equal, the hybrid runs first and the Adam arm is then
given as many steps as the hybrid actually used (``evals`` in the log). The
cold arm is given the same count as its budget and can overshoot it by up to a
chunk, so it gets at least as many evaluations as the other two, never fewer;
its ``evals`` is the count it actually used. Its ``rel_l2_warm`` is the error
at the init, where it started L-BFGS (the other two rows hold the error after
the shared Adam warm-up).

Everything but the optimizer is fixed within a seed: same init, same fixed
collocation / IC / BC sets, same loss. The network and collocation set are
smaller than Sec. 2's (this is a ~minutes experiment, not the 30 minute run),
so the absolute errors are not comparable to Sec. 2's 1.17e-2.

The log holds no timing, so a rerun on the same torch build reproduces it byte
for byte (CPU, single thread, seeded).

Run:  python experiments/optimizer_burgers.py            # run, log, figure
      python experiments/optimizer_burgers.py --figures  # redraw from the log
      python experiments/optimizer_burgers.py --quick    # tiny smoke run
"""

from __future__ import annotations

import argparse
import math

import torch

from burgers import (
    T_RANGE,
    X_RANGE,
    burgers_residual,
    initial_condition,
    rel_l2_error,
)
from common import plt, read_csv, savefig, write_csv
from pinn.losses import boundary_points, initial_points, interior_points
from pinn.model import MLP, set_seed

SEEDS = (0, 1, 2)
CONFIG = dict(n_interior=2000, width=32, depth=4, n_ic=256, n_bc=128,
              budget=3000, warm=1500, lr=1e-3, chunk_iter=10)
QUICK = dict(CONFIG, n_interior=300, width=16, depth=3, budget=60, warm=30,
             chunk_iter=5)

FIELDS = ["seed", "arm", "evals", "adam_steps", "lbfgs_iters", "rel_l2_warm",
          "rel_l2", "loss", "finite"]


def build(seed, cfg):
    """Return (model, loss_fn): fixed collocation sets, init set by ``seed``."""
    set_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    interior = interior_points(cfg["n_interior"], X_RANGE, T_RANGE, gen)
    ic = initial_points(cfg["n_ic"], X_RANGE, T_RANGE[0], gen)
    ic_target = initial_condition(ic[:, 0:1])
    left, right = boundary_points(cfg["n_bc"], X_RANGE, T_RANGE, gen)
    bc = torch.cat([left, right], dim=0)
    model = MLP(in_dim=2, out_dim=1, width=cfg["width"], depth=cfg["depth"],
                activation="tanh")

    def loss_fn():
        r = burgers_residual(model(interior), interior)
        return (torch.mean(r ** 2)
                + torch.mean((model(ic) - ic_target) ** 2)
                + torch.mean(model(bc) ** 2))

    return model, loss_fn


def adam_steps(model, loss_fn, steps, lr):
    """``steps`` Adam updates, one loss-and-gradient evaluation each."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss_fn().backward()
        opt.step()
    return steps


def lbfgs_until(model, loss_fn, evals_budget, chunk_iter):
    """L-BFGS in chunks until the closure has been called ``evals_budget`` times
    (checked between chunks). Returns (evals_used, iterations)."""
    opt = torch.optim.LBFGS(
        model.parameters(), max_iter=chunk_iter, history_size=50,
        line_search_fn="strong_wolfe", tolerance_grad=1e-12,
        tolerance_change=1e-16,
    )
    count = [0]

    def closure():
        opt.zero_grad()
        loss = loss_fn()
        loss.backward()
        count[0] += 1
        return loss

    while count[0] < evals_budget:
        before = count[0]
        opt.step(closure)
        if count[0] == before:      # converged / nothing to do: avoid spinning
            break
    state = opt.state[opt._params[0]]
    return count[0], int(state.get("n_iter", 0))


def _row(seed, arm, model, loss_fn, evals, n_adam, n_lb, warm_err):
    err = rel_l2_error(model)
    loss = float(loss_fn().item())
    ok = math.isfinite(err) and math.isfinite(loss)
    return {"seed": seed, "arm": arm, "evals": evals, "adam_steps": n_adam,
            "lbfgs_iters": n_lb, "rel_l2_warm": f"{warm_err:.6e}",
            "rel_l2": f"{err:.6e}", "loss": f"{loss:.6e}", "finite": int(ok)}


def run_seed(seed, cfg):
    """All three arms for one seed: Adam and the hybrid at exactly equal
    evaluation counts, cold L-BFGS at that count or a few past it."""
    # hybrid first: its closure count fixes the budget the Adam arm must match
    m, f = build(seed, cfg)
    adam_steps(m, f, cfg["warm"], cfg["lr"])
    warm_err = rel_l2_error(m)
    used, iters = lbfgs_until(m, f, cfg["budget"] - cfg["warm"],
                              cfg["chunk_iter"])
    total = cfg["warm"] + used
    hybrid = _row(seed, "hybrid", m, f, total, cfg["warm"], iters, warm_err)

    # one uninterrupted Adam run, so its moment estimates are never reset;
    # rel_l2_warm is the shared-prefix value the hybrid started L-BFGS from
    m, f = build(seed, cfg)
    adam_steps(m, f, total, cfg["lr"])
    adam = _row(seed, "adam", m, f, total, total, 0, warm_err)

    # L-BFGS from the same init, no warm-up: Sec. 4's "can stall" guess
    m, f = build(seed, cfg)
    init_err = rel_l2_error(m)
    used, iters = lbfgs_until(m, f, total, cfg["chunk_iter"])
    cold = _row(seed, "lbfgs", m, f, used, 0, iters, init_err)
    return [adam, hybrid, cold]


def run(quick=False):
    torch.set_num_threads(1)
    cfg = QUICK if quick else CONFIG
    rows = []
    for seed in SEEDS:
        rows += run_seed(seed, cfg)
    if not quick:               # a smoke run never touches the committed log
        write_csv("optimizer_burgers.csv", FIELDS, rows)
    return rows


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def load():
    return read_csv("optimizer_burgers.csv")


def arm_values(rows, arm, key="rel_l2"):
    return [float(r[key]) for r in sorted(rows, key=lambda r: int(r["seed"]))
            if r["arm"] == arm]


def summarize(rows=None):
    rows = rows or load()
    print(f"{'seed':>4s}  {'evals':>6s}  {'adam':>10s}  {'warm':>10s}  "
          f"{'hybrid':>10s}  {'hybrid/adam':>11s}  {'lbfgs':>10s}  "
          f"{'lbfgs evals':>11s}  {'lbfgs/adam':>10s}")
    for s in sorted({int(r["seed"]) for r in rows}):
        a = next(r for r in rows if int(r["seed"]) == s and r["arm"] == "adam")
        h = next(r for r in rows if int(r["seed"]) == s and r["arm"] == "hybrid")
        print(f"{s:4d}  {int(a['evals']):6d}  {float(a['rel_l2']):10.3e}  "
              f"{float(h['rel_l2_warm']):10.3e}  {float(h['rel_l2']):10.3e}  "
              f"{float(h['rel_l2']) / float(a['rel_l2']):11.3f}", end="")
        c = [r for r in rows if int(r["seed"]) == s and r["arm"] == "lbfgs"]
        if c:
            c = c[0]
            print(f"  {float(c['rel_l2']):10.3e}  {int(c['evals']):11d}  "
                  f"{float(c['rel_l2']) / float(a['rel_l2']):10.3f}", end="")
        print()


def make_figure(rows=None):
    rows = rows or load()
    seeds = sorted({int(r["seed"]) for r in rows})
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    xs = range(len(seeds))
    cold = any(r["arm"] == "lbfgs" for r in rows)
    w = 0.21 if cold else 0.27
    off = -1.5 * w if cold else -w
    ax.bar([x + off for x in xs],
           [float(next(r for r in rows if int(r["seed"]) == s
                       and r["arm"] == "hybrid")["rel_l2_warm"]) for s in seeds],
           w, color="#bbb", label="after Adam warmup")
    ax.bar([x + off + w for x in xs], arm_values(rows, "adam"), w,
           color="#1f77b4", label="Adam only")
    ax.bar([x + off + 2 * w for x in xs], arm_values(rows, "hybrid"), w,
           color="#2a2", label="Adam, then L-BFGS")
    if cold:
        ax.bar([x + off + 3 * w for x in xs], arm_values(rows, "lbfgs"), w,
               color="#d62728", label="L-BFGS from init")
    ax.set_xticks(list(xs))
    ax.set_xticklabels([f"seed {s}" for s in seeds])
    ax.set_yscale("log")
    ax.set_ylabel("relative L2 error vs Cole-Hopf")
    ax.set_title("Burgers PINN at equal evaluations")
    ax.set_ylim(2e-2, 1.6)
    ax.legend(loc="upper right", fontsize=7)
    savefig(fig, "optimizer_burgers.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--figures", action="store_true",
                    help="redraw the figure from the committed log, no training")
    args = ap.parse_args()
    if args.quick:
        summarize(run(quick=True))
        return
    if not args.figures:
        run()
    summarize()
    make_figure()


if __name__ == "__main__":
    main()
