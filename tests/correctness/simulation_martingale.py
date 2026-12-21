"""Checks that the simulated SPX is a martingale: E[S_T] = S_0 = 1 at every maturity of the grid.

Parameters: the corners and the centre of the sampling box for omega, with z0 = 0 and z0 = 0.5,
100,000 paths each, step 0.001, seed 7. Success: |mean(S_T) - 1| within the 99% Monte-Carlo interval.
Also reports the share of paths where S became non-positive, which the multiplicative Euler scheme allows.

Run from the project root: python -m tests.correctness.simulation_martingale
"""
import itertools
import pathlib

import numpy as np

from model.quadratic_heston import OMEGA_BOUNDS, PAPER_SPEC, simulate

OUT_DIR = pathlib.Path("out/tests/correctness")
OUT_DIR.mkdir(parents=True, exist_ok=True)

n_paths = 100_000
cases = [OMEGA_BOUNDS.mean(axis=1)] + [np.array(corner) for corner in itertools.product(*OMEGA_BOUNDS[[0, 1, 2]], [OMEGA_BOUNDS[3, 1]], [OMEGA_BOUNDS[4, 1]])]
lines = [f"{n_paths} paths, maturities {PAPER_SPEC['maturities']}"]
failures = 0
for omega in cases:
    for z0_value in (0.0, 0.5):
        S = simulate(omega, np.full(10, z0_value), PAPER_SPEC, n_paths, seed=7)["S"]
        gap = S.mean(axis=0) - 1
        half_ci = 2.576 * S.std(axis=0) / np.sqrt(n_paths)
        inside = np.abs(gap) <= half_ci
        failures += np.sum(~inside)
        lines.append(f"omega {np.round(omega, 4)}, z0 = {z0_value}: mean(S_T) - 1 = {np.round(gap, 4)}, half interval {np.round(half_ci, 4)}, non-positive paths {np.mean(S <= 0):.1e}")
lines.append(f"maturities outside the 99% interval: {failures} of {len(cases) * 2 * 4}")
(OUT_DIR / "simulation_martingale_report.txt").write_text("\n".join(lines) + "\n")
