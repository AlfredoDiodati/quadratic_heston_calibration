"""Checks the pathwise derivatives dS_T / dX0 against central finite differences on the same Brownian increments.

X0 = (S_0, Z^1_0, ..., Z^10_0) with S_0 = 100 and factors drawn from U[-0.3, 0.3], omega = (1, 1.2, 0.35, 0.2, 0.0025),
step 0.08 / 66, maturity 0.08, 200 paths, seed 5. Each coordinate of X0 is bumped by +-1e-5 (relative for S_0).
Also checks that simulate_pathwise reproduces simulate when every path starts from the same state.
Success: maximum relative difference below 1e-5 on both checks.

Run from the project root: python -m tests.correctness.pathwise_derivatives
"""
import pathlib

import numpy as np

from model.quadratic_heston import PAPER_SPEC, simulate, simulate_pathwise

OUT_DIR = pathlib.Path("out/tests/correctness")
OUT_DIR.mkdir(parents=True, exist_ok=True)

omega = np.array([1.0, 1.2, 0.35, 0.2, 0.0025])
spec = PAPER_SPEC | {"dt": 0.08 / 66}
T = [66 * spec["dt"]]
n_paths = 200
rng = np.random.default_rng(5)
X0 = np.hstack([np.full((n_paths, 1), 100.0), rng.uniform(-0.3, 0.3, (n_paths, 10))])

result = simulate_pathwise(omega, X0, spec, seed=9, record_times=T)
analytic = result["dS_dX0"][:, 0, :]
finite_difference = np.empty_like(analytic)
for j in range(11):
    bump = 1e-5 * (100.0 if j == 0 else 1.0)
    up, down = X0.copy(), X0.copy()
    up[:, j] += bump
    down[:, j] -= bump
    finite_difference[:, j] = (simulate_pathwise(omega, up, spec, 9, T)["S"][:, 0] - simulate_pathwise(omega, down, spec, 9, T)["S"][:, 0]) / (2 * bump)
derivative_error = np.max(np.abs(analytic - finite_difference) / (np.abs(finite_difference) + 1e-3))

same_start = np.tile(X0[:1], (n_paths, 1))
pathwise_S = simulate_pathwise(omega, same_start, spec, seed=9, record_times=T)["S"][:, 0]
plain_S = 100.0 * simulate(omega, X0[0, 1:], spec, n_paths, seed=9, record_times=T)["S"][:, 0]
simulation_error = np.max(np.abs(pathwise_S - plain_S) / plain_S)

lines = [
    f"maximum relative difference between pathwise and finite-difference derivatives: {derivative_error:.2e}",
    f"maximum relative difference between simulate_pathwise and simulate: {simulation_error:.2e}",
    f"pass: {derivative_error < 1e-5 and simulation_error < 1e-5}",
]
(OUT_DIR / "pathwise_derivatives_report.txt").write_text("\n".join(lines) + "\n")
