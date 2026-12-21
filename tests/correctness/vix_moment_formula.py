"""Checks the closed-form VIX^2 = (1 / Delta) int_0^Delta E[V_s | Z_0] ds against nested Monte Carlo.

For several starting factor vectors Z_0 (states reached at t = 0.05 by an outer simulation, plus Z_0 = 0),
the inner simulation starts at that state, runs the Euler scheme (A.1) over Delta = 0.08 years
(Delta must sit on the time grid), and averages V over the path by the trapezoid rule on a 0.001 grid.
Parameters: omega = (lambda, eta, a, b, c) = (1, 1.2, 0.35, 0.2, 0.0025), the hedging example of the paper.

The implicit Euler step shrinks the stationary variance of factor i by 1 / (1 + gamma_i dt / 2), which is
0.974 for gamma_10 = 542 at dt = 0.0001, so the Monte-Carlo estimate is biased downwards by an amount
proportional to dt. The test runs two inner step sizes, 0.0001 and 0.00002, with the same seeds.
Success: the gap between closed form and Monte Carlo shrinks with the step, and at the finer step the
closed form lies inside the 99% Monte-Carlo interval. The interval does not include the remaining bias.

Run from the project root: python -m tests.correctness.vix_moment_formula
"""
import pathlib

import numpy as np

from model.quadratic_heston import PAPER_SPEC, kernel, simulate, vix, vix_coefficients

OUT_DIR = pathlib.Path("out/tests/correctness")
OUT_DIR.mkdir(parents=True, exist_ok=True)

omega = np.array([1.0, 1.2, 0.35, 0.2, 0.0025])
window = 0.08
n_inner_paths = 20_000

outer = simulate(omega, np.zeros(10), PAPER_SPEC, n_paths=3, seed=1, record_times=[0.05])
states = np.vstack([np.zeros(10), outer["Z_i"][:, 0, :]])
coefficients = vix_coefficients(omega, PAPER_SPEC | {"vix_window": window})
c_i, _ = kernel(PAPER_SPEC["alpha"], PAPER_SPEC["n"], PAPER_SPEC["x_star"])
lambda_, eta, a, b, c = omega
record_times = np.round(np.arange(1, 81) * 0.001, 6)

lines = [f"omega {omega}, window {window}, {n_inner_paths} inner paths, 99% intervals"]
for s, Z_0 in enumerate(states):
    closed_form = vix(Z_0, coefficients) ** 2
    lines.append(f"state {s}: Z_0 = {Z_0 @ c_i:+.3f}, closed-form VIX^2 {closed_form:.6f}")
    for dt in (0.0001, 0.00002):
        inner = simulate(omega, Z_0, PAPER_SPEC | {"dt": dt}, n_inner_paths, seed=100 + s, record_times=record_times)
        V_path = a * (inner["Z_i"] @ c_i - b) ** 2 + c
        V_0 = a * (Z_0 @ c_i - b) ** 2 + c
        V_all = np.hstack([np.full((n_inner_paths, 1), V_0), V_path])
        path_average = (0.5 * (V_all[:, :-1] + V_all[:, 1:])).mean(axis=1)
        mc_mean = path_average.mean()
        mc_half_ci = 2.576 * path_average.std() / np.sqrt(n_inner_paths)
        lines.append(
            f"  dt {dt}: Monte-Carlo {mc_mean:.6f} +- {mc_half_ci:.6f}, relative gap "
            f"{(closed_form - mc_mean) / closed_form:+.2%}, inside: {abs(closed_form - mc_mean) <= mc_half_ci}"
        )
(OUT_DIR / "vix_moment_formula_report.txt").write_text("\n".join(lines) + "\n")
