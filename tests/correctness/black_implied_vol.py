"""Round trip of the Black implied volatility: price at a known sigma, invert, compare.

Grid: sigma in 0.05..3, maturity in 0.01..0.1 years, log-moneyness log(K / F) in -0.3..0.3, F = 1,
out-of-the-money options only (puts below the forward, calls at and above).
Success: maximum absolute error in sigma below 1e-6 over options priced above 1e-12 (a Monte-Carlo price
from N paths cannot resolve prices below about 1 / N, so smaller prices never reach the inversion).

Run from the project root: python -m tests.correctness.black_implied_vol
"""
import pathlib

import numpy as np

from model._black import black_price, implied_vol

OUT_DIR = pathlib.Path("out/tests/correctness")
OUT_DIR.mkdir(parents=True, exist_ok=True)

sigma, T, k = np.meshgrid(np.linspace(0.05, 3, 30), np.linspace(0.01, 0.1, 10), np.linspace(-0.3, 0.3, 25), indexing="ij")
is_call = k >= 0
K = np.exp(k)
price = np.array([black_price(1.0, K_, T_, s_, c_) for K_, T_, s_, c_ in zip(K.ravel(), T.ravel(), sigma.ravel(), is_call.ravel())]).reshape(K.shape)
recovered = implied_vol(price, 1.0, K, T, is_call)
error = np.abs(recovered - sigma)[price > 1e-12]
lines = [
    f"options on the grid: {price.size}, priced above 1e-12: {error.size}",
    f"non-finite recoveries above 1e-12: {np.sum(~np.isfinite(error))}",
    f"maximum absolute error in sigma: {np.max(error):.2e}",
    f"pass: {np.max(error) < 1e-6}",
]
(OUT_DIR / "black_implied_vol_report.txt").write_text("\n".join(lines) + "\n")
