"""Checks that every library the project relies on imports and does its basic job.

Writes out/tests/correctness/environment_check_report.txt and
out/tests/correctness/environment_check_plot.pdf.
"""
import pathlib

import jax
import jax.numpy as jnp
import numba
import numpy as np
import optax
import pandas as pd
import plotly
import plotly.graph_objects as go
import py7zr
import scipy

OUT_DIR = pathlib.Path(__file__).resolve().parents[2] / "out" / "tests" / "correctness"
OUT_DIR.mkdir(parents=True, exist_ok=True)


@numba.njit(cache=True)
def sum_of_squares(x):
    total = 0.0
    for value in x:
        total += value * value
    return total


lines = []
for module in (np, numba, jax, optax, pd, plotly, scipy, py7zr):
    lines.append(f"{module.__name__} {module.__version__}")
lines.append(f"jax devices {jax.devices()}")

x = np.arange(5.0)
lines.append(f"numba sum of squares of 0..4 = {sum_of_squares(x)} (expected 30.0)")

grad_of_sum_of_squares = jax.grad(lambda v: jnp.sum(v ** 2))(jnp.arange(5.0))
lines.append(f"jax gradient of sum of squares at 0..4 = {np.asarray(grad_of_sum_of_squares)} (expected 0 2 4 6 8)")

figure = go.Figure(go.Scatter(x=x, y=x ** 2))
try:
    figure.write_image(OUT_DIR / "environment_check_plot.pdf")
    lines.append("plotly pdf export ok")
except Exception as error:
    lines.append(f"plotly pdf export FAILED: {type(error).__name__}")
    figure.write_html(OUT_DIR / "environment_check_plot.html")
    lines.append("plotly html export ok")

(OUT_DIR / "environment_check_report.txt").write_text("\n".join(lines) + "\n")
