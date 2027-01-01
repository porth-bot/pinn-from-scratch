"""Regenerate every committed figure from committed logs and checkpoints.

No training. Training this repo end to end is roughly three hours of CPU --
the Burgers run alone is ~30 minutes of Adam, and the spectral-bias sweep is
twelve PINN solves -- so the artifacts ship with the repo and this script turns
them back into the figures:

    logs/*.csv                  -> heat_convergence, spectral_regression,
                                   spectral_pinn, optimizer_study, optimizer_burgers,
                                   second_order, resampled_points,
                                   crank_nicolson, inverse, highd_mesh,
                                   highd_pinn, highd_crossover, highd_hjb,
                                   highd_degrade, highd_arch, wave,
                                   wave_leapfrog
    logs + checkpoints/*.pt     -> spectral_fix, hard_bc
    checkpoints/*.pt            -> heat_error, burgers_error, burgers_slices,
                                   adaptive_collocation

The split is not arbitrary: a figure of a *curve* can come from a CSV, but a
figure of a *field* (an error heatmap, a profile, a slice) is a picture of the
trained network itself, and only the weights can reproduce that. See
``pinn/checkpoints.py`` for the format and why the constructor config travels
with the state dict.

Artifacts are checked for presence first, so a missing or renamed file fails
loudly here rather than deep inside a plotting call, and
``tests/test_reproduce_figures.py`` asserts that FIGURES matches the contents
of ``figures/`` in both directions -- a new figure without a replay path fails
the suite instead of silently becoming unreproducible.

Run:  python experiments/reproduce_figures.py
"""

import sys
from pathlib import Path

import adaptive_collocation
import burgers
import crank_nicolson
import hard_bc
import heat
import highd_crossover
import highd_degrade
import highd_arch
import highd_hjb
import highd_mesh
import highd_pinn
import inverse
import loss_weighting
import optimizer_burgers
import optimizer_study
import resampled_points
import second_order
import spectral_bias
import wave
import wave_leapfrog

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "logs"
CKPTS = ROOT / "checkpoints"

# Every figure this script regenerates, i.e. every figure the repo ships.
FIGURES = (
    "heat_error.png",             # heat, from the checkpoint
    "heat_convergence.png",       # heat, from the sweep CSVs
    "burgers_error.png",          # burgers, from the checkpoint
    "burgers_slices.png",         # burgers, from the checkpoint
    "spectral_regression.png",    # spectral_bias, from CSV
    "spectral_pinn.png",          # spectral_bias, from CSV
    "spectral_fix.png",           # spectral_bias, CSV + the two k=32 checkpoints
    "optimizer_study.png",        # optimizer_study, from CSVs
    "optimizer_burgers.png",      # optimizer_burgers, from its CSV
    "second_order.png",           # second_order, from its CSV
    "resampled_points.png",       # resampled_points, from its CSV
    "crank_nicolson.png",         # crank_nicolson, from CSV
    "adaptive_collocation.png",   # adaptive_collocation, from 3 checkpoints
    "hard_bc.png",                # hard_bc, from CSV + the ansatz checkpoint
    "inverse.png",                # inverse, from the two sweep CSVs
    "loss_weighting.png",         # loss_weighting, from its two CSVs
    "highd_mesh.png",             # highd_mesh, from its two cost CSVs
    "highd_pinn.png",             # highd_pinn, from the sweep/trace/cost CSVs
    "highd_crossover.png",        # highd_crossover, from its mesh/pinn/probe CSVs
    "highd_hjb.png",              # highd_hjb, from its sweep/trace CSVs
    "highd_degrade.png",          # highd_degrade, from its cells/geometry/fit CSVs
    "highd_arch.png",             # highd_arch, from its sweep CSV
    "wave.png",                   # wave, from its cells/trace CSVs
    "wave_leapfrog.png",          # wave_leapfrog, from its sweep/order CSVs
)

LOG_FILES = (
    "heat_collocation.csv", "heat_width.csv",
    "spectral_regression.csv", "spectral_pinn.csv", "spectral_long.csv",
    "optimizer_adam.csv", "optimizer_lbfgs.csv", "optimizer_hybrid.csv",
    "optimizer_burgers.csv", "second_order.csv", "resampled_points.csv",
    "crank_nicolson.csv", "hard_bc.csv", "adaptive_collocation.csv",
    "inverse.csv", "inverse_trace.csv",
    "loss_weighting.csv", "loss_weighting_trace.csv",
    "highd_mesh_cost.csv", "highd_mesh_extrapolated.csv",
    "highd_mesh_order.csv", "highd_mesh_flat.csv", "highd_mesh_steps.csv",
    "highd_pinn_sweep.csv", "highd_pinn_trace.csv", "highd_pinn_cost.csv",
    "highd_crossover_mesh.csv", "highd_crossover_pinn.csv",
    "highd_crossover_probe.csv", "highd_crossover_probe_trace.csv",
    "highd_crossover_summary.csv",
    "highd_hjb_sweep.csv", "highd_hjb_trace.csv",
    "highd_hjb_metric.csv", "highd_hjb_check.csv",
    "highd_degrade_cells.csv", "highd_degrade_trace.csv",
    "highd_degrade_geometry.csv", "highd_degrade_fit.csv",
    "highd_arch.csv",
    "wave_cells.csv", "wave_trace.csv", "wave_check.csv",
    "wave_leapfrog.csv", "wave_leapfrog_order.csv",
)

CKPT_FILES = (
    heat.CKPT,
    burgers.CKPT,
    hard_bc.CKPT,
    spectral_bias.ckpt_name("plain", max(spectral_bias.K_VALUES)),
    spectral_bias.ckpt_name("fourier", max(spectral_bias.K_VALUES)),
) + tuple(adaptive_collocation.ckpt_name(m) for m in adaptive_collocation.ARMS)


def check_artifacts():
    """Return the list of missing committed files the figures need (empty if OK)."""
    missing = [f"logs/{n}" for n in LOG_FILES if not (LOGS / n).exists()]
    missing += [f"checkpoints/{n}" for n in CKPT_FILES if not (CKPTS / n).exists()]
    return missing


def main():
    missing = check_artifacts()
    if missing:
        print("ERROR: missing committed artifacts required to reproduce figures:")
        for m in missing:
            print(f"  - {m}")
        print("Re-run the experiment that produces them (see README 'Reproduce').")
        return 1

    for label, fn in (
        ("heat equation (error field + convergence)", heat.figures_from_committed),
        ("Burgers (error field + slices)", burgers.figures_from_committed),
        ("spectral bias (regression, sweep, failure/fix)",
         spectral_bias.figures_from_committed),
        ("optimizer study (Adam vs L-BFGS)", optimizer_study.make_figure),
        ("optimizer study on Burgers (Adam vs Adam then L-BFGS)",
         optimizer_burgers.make_figure),
        ("Levenberg-Marquardt on Burgers (training vs fresh residual)",
         second_order.make_figure),
        ("redrawn collocation points on Burgers", resampled_points.make_figure),
        ("Crank-Nicolson baseline", crank_nicolson.figures_from_committed),
        ("adaptive collocation (RAD vs RAR)",
         adaptive_collocation.figures_from_committed),
        ("hard boundary conditions", hard_bc.figures_from_committed),
        ("inverse problem (alpha recovery)", inverse.figures_from_committed),
        ("loss weighting (residual vs IC/BC balance)",
         loss_weighting.figures_from_committed),
        ("high-d mesh baseline (cost to fixed accuracy vs d)",
         highd_mesh.figures_from_committed),
        ("high-d PINN sweep (error and cost vs d)",
         highd_pinn.figures_from_committed),
        ("high-d crossover (mesh vs PINN at equal accuracy)",
         highd_crossover.figures_from_committed),
        ("high-d HJB (a second PDE at the same budget)",
         highd_hjb.figures_from_committed),
        ("high-d degradation (which part of the method fails)",
         highd_degrade.figures_from_committed),
        ("high-d architecture (does a different network fix it)",
         highd_arch.figures_from_committed),
        ("wave equation (d'Alembert truth, kink error, energy)",
         wave.figures_from_committed),
        ("wave equation, leapfrog baseline (order, cost, energy)",
         wave_leapfrog.figures_from_committed),
    ):
        print(f"\n>>> {label}")
        fn()

    print(f"\nAll {len(FIGURES)} figures reproduced into figures/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
