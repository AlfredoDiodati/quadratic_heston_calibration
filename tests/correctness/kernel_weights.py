"""Checks the kernel weights c_i, gamma_i against Appendix A of the paper.

The paper reports gamma_10 = 542.32 for n = 10, x_star = 3.92, alpha = 0.51, and x_star = 3.92 as the
minimiser of the L2(0, 0.1) distance between K^n and the fractional kernel K for n = 10, alpha = 0.51.
The exact L2 distance (closed form below) decreases monotonically in x_star, because it is dominated by
the singularity of K at 0, so it has no interior minimiser. The paper must have used a discretised
integral; a grid of 1000 points on [0.001, 0.1] gives values close to Figure A.1, not identical.
The project uses the paper's x_star = 3.92 directly.

Run from the project root: python -m tests.correctness.kernel_weights
"""
import math
import pathlib

import numpy as np
import plotly.graph_objects as go
from scipy.optimize import minimize_scalar
from scipy.special import gammainc

from model.quadratic_heston import kernel

OUT_DIR = pathlib.Path("out/tests/correctness")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def fractional_kernel(t, alpha):
    return t ** (alpha - 1) / math.gamma(alpha)


def exact_l2_distance(alpha, n, x_star, T):
    c_i, gamma_i = kernel(alpha, n, x_star)
    gamma_sum = gamma_i[:, None] + gamma_i[None, :]
    approximation_squared = np.sum(np.outer(c_i, c_i) * (1 - np.exp(-gamma_sum * T)) / gamma_sum)
    cross = np.sum(c_i * gamma_i ** (-alpha) * gammainc(alpha, gamma_i * T))
    exact_squared = T ** (2 * alpha - 1) / ((2 * alpha - 1) * math.gamma(alpha) ** 2)
    return math.sqrt(approximation_squared - 2 * cross + exact_squared)


def grid_l2_distance(alpha, n, x_star, t):
    c_i, gamma_i = kernel(alpha, n, x_star)
    return math.sqrt(np.mean((np.exp(-np.outer(t, gamma_i)) @ c_i - fractional_kernel(t, alpha)) ** 2) * (t[-1] - t[0]))


def optimal_x_star(alpha, n, t):
    result = minimize_scalar(lambda log_x: grid_l2_distance(alpha, n, math.exp(log_x), t), bounds=(1e-3, 5.0), method="bounded")
    return math.exp(result.x)


lines = []
c_i, gamma_i = kernel(0.51, 10, 3.92)
lines.append(f"gamma_10 at alpha 0.51, n 10, x_star 3.92: {gamma_i[-1]:.2f} (paper: 542.32)")
lines.append(f"log c_i: {np.round(np.log(c_i), 2)}")
lines.append(f"log gamma_i: {np.round(np.log(gamma_i), 2)}")

lines.append("exact L2(0, 0.1) distance between K^10 and K, alpha 0.51, as a function of x_star (no interior minimum):")
for x_star in (2, 3.92, 10, 30, 100):
    lines.append(f"x_star {x_star}: {exact_l2_distance(0.51, 10, x_star, 0.1):.4f}")

t = np.linspace(0.001, 0.1, 1000)
lines.append("x_star minimising the L2 distance on 1000 equally spaced points of [0.001, 0.1], paper Figure A.1 in brackets:")
paper_values = {(5, 0.51): 18.71, (10, 0.51): 3.92, (20, 0.51): 2.10, (50, 0.51): 1.45, (100, 0.51): 1.26, (10, 0.6): 3.94, (10, 0.7): 5.59}
for (n, alpha), paper_value in paper_values.items():
    lines.append(f"n {n} alpha {alpha}: {optimal_x_star(alpha, n, t):.2f} ({paper_value})")

t_plot = np.linspace(0.001, 0.1, 400)
figure = go.Figure()
figure.add_trace(go.Scatter(x=t_plot, y=fractional_kernel(t_plot, 0.51), name="K(t)"))
for n in (5, 10, 20, 50, 100):
    c_n, gamma_n = kernel(0.51, n, optimal_x_star(0.51, n, t) if n != 10 else 3.92)
    figure.add_trace(go.Scatter(x=t_plot, y=np.exp(-np.outer(t_plot, gamma_n)) @ c_n, name=f"K^n, n = {n}"))
figure.update_layout(title="Fractional kernel and its multi-factor approximation, alpha = 0.51 (Figure A.2)", xaxis_title="t", yaxis_title="kernel")
figure.write_html(OUT_DIR / "kernel_weights_figure_A2.html")

(OUT_DIR / "kernel_weights_report.txt").write_text("\n".join(lines) + "\n")
