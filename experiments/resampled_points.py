"""Two ways around too few collocation points: redraw them, or warm up first.

Sec. 19 found that 2000 fixed interior points let a strong optimizer satisfy the
PDE at the points and not between them, and that 8000 points mostly fixed it.
It named two things it had not run, and this script runs them on the same
problem, network, inits and float64:

  lm      Levenberg-Marquardt with 2000 points, STEPS steps, where the interior
          points are fixed (redraw = 0), or replaced by a new uniform draw every
          10 steps or every step. The first draw is Sec. 19's set, so the fixed
          arm's first 100 steps are Sec. 19's run.
  hybrid  Adam for WARM evaluations, then torch L-BFGS up to EVALS in total
          (Sec. 18's split), with 2000 and 8000 fixed points.

Redrawing leaves the optimizer alone. Each block between two draws is an
ordinary ``levenberg_marquardt`` run on one set, and only the damping is carried
over to the next. Every accepted step therefore lowers the loss on the set it
was computed on, but the loss may jump when the set changes.

The log has no timing (the script prints seconds), so a rerun on the same torch
build reproduces it.

Run:  python experiments/resampled_points.py            # run, log, figure
      python experiments/resampled_points.py --figures  # redraw from the log
      python experiments/resampled_points.py --quick    # tiny smoke run
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time

import torch

import optimizer_burgers as ob
import second_order as so
from burgers import T_RANGE, X_RANGE
from common import plt, read_csv, savefig, write_csv
from pinn.gauss_newton import levenberg_marquardt
from pinn.losses import interior_points

SEEDS = (0, 1, 2)
# (arm, interior points, steps between redraws; 0 = never)
CELLS = (("lm", 2000, 0), ("lm", 2000, 10), ("lm", 2000, 1),
         ("hybrid", 2000, 0), ("hybrid", 8000, 0))
CONFIG = dict(so.CONFIG, steps=400, every=20, warm=1500, lr=1e-3, cells=CELLS)
QUICK = dict(so.QUICK, steps=6, every=2, warm=10, lr=1e-3,
             cells=(("lm", 40, 0), ("lm", 40, 1), ("hybrid", 40, 0)))
DRAW_SEED = 2000        # added to the seed: the stream the redrawn sets come from
JOBS = 4                # processes, one thread each

FIELDS = ["seed", "arm", "n_interior", "redraw", "step", "loss", "pde_train",
          "pde_fresh", "rel_l2"]


def lm_redrawn(prob, seed, steps, redraw, callback):
    """Levenberg-Marquardt for up to ``steps`` accepted steps on ``prob``, with
    a new uniform interior set after every ``redraw`` of them (0 = never).
    ``callback(k, theta, loss)`` sees the init and every accepted step."""
    gen = torch.Generator().manual_seed(seed + DRAW_SEED)
    block = redraw or steps
    theta, lam, done = prob.theta0, 1e-2, 0
    for start in range(0, steps, block):
        if start:
            prob.interior = interior_points(len(prob.interior), X_RANGE, T_RANGE,
                                            gen).detach().double()

        def report(k, th, loss):
            if k or not start:      # a later block's k = 0 was already reported
                callback(done + k, th, loss)

        theta, info = levenberg_marquardt(
            prob.residual, prob.jacobian, theta, min(block, steps - start),
            lam=lam, callback=report)
        lam, done = info["lam"], done + info["steps"]
    return theta, done


def run_cell(job):
    """One (seed, arm, n_interior, redraw) cell: its rows, and its seconds."""
    seed, arm, n, redraw, cfg = job
    torch.set_num_threads(1)
    prob = so.Problem(seed, n, cfg)
    rows = []

    def record(step, theta, loss):
        rows.append({
            "seed": seed, "arm": arm, "n_interior": n, "redraw": redraw,
            "step": step, "loss": f"{loss:.6e}",
            "pde_train": f"{prob.pde_ms(theta, prob.interior):.6e}",
            "pde_fresh": f"{prob.pde_ms(theta, prob.fresh):.6e}",
            "rel_l2": f"{prob.rel_l2(theta):.6e}"})

    start = time.perf_counter()
    if arm == "lm":
        lm_redrawn(prob, seed, cfg["steps"], redraw,
                   lambda k, th, loss: k % cfg["every"] == 0 and record(k, th, loss))
    else:
        loss = prob.autograd_loss
        record(0, prob.theta0, loss().item())
        ob.adam_steps(prob.model, loss, cfg["warm"], cfg["lr"])
        record(cfg["warm"], prob.flat(), loss().item())
        used, _ = ob.lbfgs_until(prob.model, loss, cfg["evals"] - cfg["warm"], 10)
        record(cfg["warm"] + used, prob.flat(), loss().item())
    return rows, time.perf_counter() - start


def run(quick=False):
    cfg = QUICK if quick else CONFIG
    jobs = [(s, *cell, cfg) for cell in cfg["cells"] for s in SEEDS]
    if quick:
        out = [run_cell(j) for j in jobs]
    else:
        with mp.get_context("spawn").Pool(JOBS) as pool:
            out = pool.map(run_cell, jobs, chunksize=1)
    for (s, arm, n, redraw, _), (_, sec) in zip(jobs, out):
        print(f"seed {s} {arm:>6s} n={n} redraw={redraw}: {sec:.0f} s")
    rows = [r for cell, _ in out for r in cell]
    if not quick:               # a smoke run never touches the committed log
        write_csv("resampled_points.csv", FIELDS, rows)
    return rows


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def load():
    return read_csv("resampled_points.csv")


def traces(rows):
    """{(arm, n, redraw, seed): [rows in step order]}"""
    out = {}
    for r in rows:
        key = (r["arm"], int(r["n_interior"]), int(r["redraw"]), int(r["seed"]))
        out.setdefault(key, []).append(r)
    return out


def summarize(rows=None):
    print(f"{'arm':>6s} {'n':>5s} {'redraw':>6s} {'seed':>4s} {'step':>5s} "
          f"{'loss':>10s} {'pde train':>10s} {'pde fresh':>10s} {'rel L2':>9s}")
    for (arm, n, redraw, s), tr in traces(rows or load()).items():
        for r in tr:
            if arm == "lm" and int(r["step"]) not in (100, 200, int(tr[-1]["step"])):
                continue
            print(f"{arm:>6s} {n:5d} {redraw:6d} {s:4d} {int(r['step']):5d} "
                  f"{float(r['loss']):10.2e} {float(r['pde_train']):10.2e} "
                  f"{float(r['pde_fresh']):10.2e} {float(r['rel_l2']):9.2e}")


def make_figure(rows=None):
    tr = traces(rows or load())
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.1))
    arms = ((0, "#d62728", "fixed"), (10, "#7f7f7f", "redrawn every 10 steps"),
            (1, "#1f77b4", "redrawn every step"))
    for ax, key in zip(axes, ("pde_fresh", "rel_l2")):
        for redraw, color, label in arms:
            for s in SEEDS:
                t = tr["lm", 2000, redraw, s]
                ax.plot([int(r["step"]) for r in t], [float(r[key]) for r in t],
                        color=color, lw=1.1, label=label if s == SEEDS[0] else None)
        ax.set_yscale("log")
        ax.set_xlabel("LM step")
    axes[0].set_ylabel("mean squared PDE residual, fresh points")
    axes[1].set_ylabel("relative L2 error vs Cole-Hopf")
    axes[1].legend(fontsize=7, loc="upper right", title="2000 interior points",
                   title_fontsize=7)
    fig.tight_layout()
    savefig(fig, "resampled_points.png")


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
