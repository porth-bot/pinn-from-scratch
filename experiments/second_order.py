"""Levenberg-Marquardt on the Burgers shock, and what its low loss is worth.

Sec. 18 ended on a puzzle: L-BFGS cut the training loss far below Adam's and
could still leave a worse solution. This script tests an explanation. The
network has 3297 parameters and Sec. 18's loss has 2000 interior points plus 512
initial and boundary ones, so there are fewer equations than unknowns and an
optimizer that is good enough can satisfy the PDE at the points and nowhere
else. If so, (a) the PDE residual at fresh points should separate from the
residual at the training points, and (b) more points should close the gap.

Arms, all from the same init per seed (Sec. 18's network and init), in float64:

  lm     Levenberg-Marquardt (``pinn/gauss_newton.py``), STEPS steps, with
         2000, 4000 and 8000 interior points (2512, 4512, 8512 equations)
  lbfgs  cold torch L-BFGS for EVALS loss-and-gradient evaluations, with 2000
         and 8000 points: the control for whether (b) is about the points or
         about the optimizer

The two optimizers are NOT at equal cost: an LM step solves a system with
min(equations, parameters) unknowns. The script prints seconds per cell and the
log leaves them out, so a rerun on the same torch build reproduces it exactly.

Run:  python experiments/second_order.py            # run, log, figure
      python experiments/second_order.py --figures  # redraw from the log
      python experiments/second_order.py --quick    # tiny smoke run
"""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import time

import numpy as np
import torch
from torch.func import functional_call, grad, jvp, vmap

import optimizer_burgers as ob
from burgers import (
    NU,
    T_RANGE,
    X_RANGE,
    _eval_grid,
    burgers_exact,
    burgers_residual,
    initial_condition,
)
from common import plt, read_csv, savefig, write_csv
from pinn.gauss_newton import levenberg_marquardt
from pinn.losses import boundary_points, initial_points, interior_points
from pinn.model import MLP, set_seed

SEEDS = (0, 1, 2)
CONFIG = dict(width=32, depth=4, n_ic=256, n_bc=128, steps=100, evals=3000,
              every=5, n_fresh=20000,
              cells=(("lm", 2000), ("lm", 4000), ("lm", 8000),
                     ("lbfgs", 2000), ("lbfgs", 8000)))
QUICK = dict(CONFIG, width=8, depth=2, n_ic=16, n_bc=8, steps=6, evals=20,
             every=2, n_fresh=200, cells=(("lm", 40), ("lm", 200), ("lbfgs", 40)))
FRESH_SEED = 1000       # added to the seed: points no arm trains on
JOBS = 1                # processes; an 8000-point cell peaks near 1.1 GB
CHUNK = 500             # points per vmap batch, which is what bounds the memory

FIELDS = ["seed", "arm", "n_interior", "equations", "params", "step", "loss",
          "pde_train", "pde_fresh", "rel_l2"]


class Problem:
    """Sec. 18's Burgers least-squares problem as functions of a flat float64
    parameter vector. At 2000 points the sets are Sec. 18's own."""

    def __init__(self, seed, n_interior, cfg):
        set_seed(seed)
        self.model = MLP(in_dim=2, out_dim=1, width=cfg["width"],
                         depth=cfg["depth"], activation="tanh").double()
        gen = torch.Generator().manual_seed(seed)
        self.interior = interior_points(n_interior, X_RANGE, T_RANGE, gen).detach().double()
        self.ic = initial_points(cfg["n_ic"], X_RANGE, T_RANGE[0], gen).double()
        self.bc = torch.cat(boundary_points(cfg["n_bc"], X_RANGE, T_RANGE, gen)).double()
        self.ic_target = initial_condition(self.ic[:, 0])
        gen = torch.Generator().manual_seed(seed + FRESH_SEED)
        self.fresh = interior_points(cfg["n_fresh"], X_RANGE, T_RANGE, gen).detach().double()
        self.scale = [len(p) ** -0.5 for p in (self.interior, self.ic, self.bc)]
        self.names = [n for n, _ in self.model.named_parameters()]
        self.shapes = [p.shape for p in self.model.parameters()]
        self.sizes = [p.numel() for p in self.model.parameters()]
        self.theta0 = self.flat()
        _, _, XX, TT = _eval_grid()
        self.grid = torch.tensor(np.stack([XX.ravel(), TT.ravel()], axis=1))
        self.truth = burgers_exact(XX, TT).ravel()

    def flat(self):
        return torch.cat([p.detach().ravel() for p in self.model.parameters()])

    def _params(self, theta):
        return {n: c.reshape(s) for n, c, s in
                zip(self.names, theta.split(self.sizes), self.shapes)}

    def u(self, theta, z):
        """The network at one point z = (x, t)."""
        return functional_call(self.model, self._params(theta), (z[None],))[0, 0]

    def pde(self, theta, z):
        """u_t + u u_x - nu u_xx at one point; u_xx is forward over reverse."""
        du = grad(self.u, argnums=1)
        e_x = torch.tensor([1.0, 0.0], dtype=z.dtype)
        g, h = jvp(lambda y: du(theta, y), (z,), (e_x,))
        return g[1] + self.u(theta, z) * g[0] - NU * h[0]

    def residual(self, theta):
        """The stacked, scaled residuals: residual @ residual is the loss."""
        a, b, c = self.scale
        at = lambda fn, pts: vmap(lambda z: fn(theta, z), chunk_size=CHUNK)(pts)  # noqa: E731
        with torch.no_grad():
            return torch.cat([a * at(self.pde, self.interior),
                              b * (at(self.u, self.ic) - self.ic_target),
                              c * at(self.u, self.bc)])

    def jacobian(self, theta):
        """d residual / d theta, one row per equation, filled in place: at 8000
        points it is 220 MB and concatenating pieces would hold it three times."""
        blocks = zip((self.pde, self.u, self.u),
                     (self.interior, self.ic, self.bc), self.scale)
        J = torch.empty(sum(map(len, (self.interior, self.ic, self.bc))),
                        len(theta), dtype=theta.dtype)
        i = 0
        with torch.no_grad():
            for fn, pts, scale in blocks:
                rows = vmap(grad(fn), (None, 0))
                for z in pts.split(CHUNK):
                    J[i:i + len(z)] = scale * rows(theta, z)
                    i += len(z)
        return J

    def pde_ms(self, theta, pts):
        """Mean squared PDE residual over ``pts``."""
        with torch.no_grad():
            r = vmap(lambda z: self.pde(theta, z), chunk_size=CHUNK)(pts)
            return float((r ** 2).mean())

    def rel_l2(self, theta):
        with torch.no_grad():
            v = functional_call(self.model, self._params(theta), (self.grid,))
        v = v.numpy().ravel()
        return float(np.linalg.norm(v - self.truth) / np.linalg.norm(self.truth))

    def autograd_loss(self):
        """The same loss through ``pinn.derivatives``, for L-BFGS."""
        pts = self.interior.clone().requires_grad_(True)
        return (torch.mean(burgers_residual(self.model(pts), pts) ** 2)
                + torch.mean((self.model(self.ic)[:, 0] - self.ic_target) ** 2)
                + torch.mean(self.model(self.bc) ** 2))


def run_cell(job):
    """One (seed, arm, n_interior) cell: its rows, and its seconds."""
    seed, arm, n, cfg = job
    torch.set_num_threads(1)
    prob = Problem(seed, n, cfg)
    rows = []

    def record(step, theta, loss):
        rows.append({
            "seed": seed, "arm": arm, "n_interior": n,
            "equations": n + cfg["n_ic"] + 2 * cfg["n_bc"],
            "params": len(theta), "step": step, "loss": f"{loss:.6e}",
            "pde_train": f"{prob.pde_ms(theta, prob.interior):.6e}",
            "pde_fresh": f"{prob.pde_ms(theta, prob.fresh):.6e}",
            "rel_l2": f"{prob.rel_l2(theta):.6e}"})

    start = time.perf_counter()
    if arm == "lm":
        last = {}

        def callback(k, theta, loss):
            last.update(k=k, theta=theta, loss=loss)
            if k % cfg["every"] == 0:
                record(k, theta, loss)

        levenberg_marquardt(prob.residual, prob.jacobian, prob.theta0,
                            cfg["steps"], callback=callback)
        if rows[-1]["step"] != last["k"]:       # stopped early, between records
            record(last["k"], last["theta"], last["loss"])
    else:
        record(0, prob.theta0, prob.autograd_loss().item())
        used, _ = ob.lbfgs_until(prob.model, prob.autograd_loss, cfg["evals"], 10)
        record(used, prob.flat(), prob.autograd_loss().item())
    return rows, time.perf_counter() - start


def run(quick=False):
    cfg = QUICK if quick else CONFIG
    jobs = [(s, arm, n, cfg) for arm, n in cfg["cells"] for s in SEEDS]
    if quick:
        out = [run_cell(j) for j in jobs]
    else:
        # largest first, so the pool does not end on one long cell
        order = sorted(range(len(jobs)), key=lambda i: -jobs[i][2])
        with mp.get_context("spawn").Pool(JOBS) as pool:
            done = pool.map(run_cell, [jobs[i] for i in order], chunksize=1)
        out = [r for _, r in sorted(zip(order, done), key=lambda p: p[0])]
    for (s, arm, n, _), (_, sec) in zip(jobs, out):
        print(f"seed {s} {arm:>5s} n={n}: {sec:.0f} s")
    rows = [r for cell, _ in out for r in cell]
    if not quick:               # a smoke run never touches the committed log
        write_csv("second_order.csv", FIELDS, rows)
    return rows


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def load():
    return read_csv("second_order.csv")


def traces(rows):
    """{(arm, n, seed): [rows in step order]}"""
    out = {}
    for r in rows:
        out.setdefault((r["arm"], int(r["n_interior"]), int(r["seed"])), []).append(r)
    return out


def summarize(rows=None):
    print(f"{'arm':>5s} {'n':>5s} {'seed':>4s} {'step':>5s} {'loss':>10s} "
          f"{'pde train':>10s} {'pde fresh':>10s} {'fresh/train':>11s} {'rel L2':>9s}")
    for (arm, n, s), tr in traces(rows or load()).items():
        r = tr[-1]
        a, b = float(r["pde_train"]), float(r["pde_fresh"])
        print(f"{arm:>5s} {n:5d} {s:4d} {int(r['step']):5d} {float(r['loss']):10.2e} "
              f"{a:10.2e} {b:10.2e} {b / a if a else math.inf:11.2f} "
              f"{float(r['rel_l2']):9.2e}")


def make_figure(rows=None):
    tr = traces(rows or load())
    sizes = sorted({n for arm, n, _ in tr if arm == "lm"})
    seeds = sorted({s for _, _, s in tr})
    fig, axes = plt.subplots(1, len(sizes) + 1, figsize=(2.6 * (len(sizes) + 1), 2.9))
    colors = ["#d62728", "#7f7f7f", "#1f77b4"]
    for ax, n in zip(axes, sizes):
        for s in seeds:
            t = tr["lm", n, s]
            k = [int(r["step"]) for r in t]
            ax.plot(k, [float(r["pde_train"]) for r in t], color="#1f77b4", lw=1.1,
                    label="training points" if s == seeds[0] else None)
            ax.plot(k, [float(r["pde_fresh"]) for r in t], color="#d62728", lw=1.1,
                    ls="--", label="fresh points" if s == seeds[0] else None)
        ax.set_yscale("log")
        ax.set_ylim(1e-7, 1e1)
        ax.set_xlabel("LM step")
        ax.set_title(f"{n} interior points", fontsize=9)
    axes[0].set_ylabel("mean squared PDE residual")
    axes[0].legend(fontsize=7, loc="lower left")
    for n, c in zip(sizes, colors):
        for s in seeds:
            t = tr["lm", n, s]
            axes[-1].plot([int(r["step"]) for r in t], [float(r["rel_l2"]) for r in t],
                          color=c, lw=1.1, label=f"{n}" if s == seeds[0] else None)
    axes[-1].set_yscale("log")
    axes[-1].set_xlabel("LM step")
    axes[-1].set_title("relative L2 error", fontsize=9)
    axes[-1].legend(fontsize=7, loc="lower left", title="points", title_fontsize=7)
    fig.tight_layout()
    savefig(fig, "second_order.png")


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
