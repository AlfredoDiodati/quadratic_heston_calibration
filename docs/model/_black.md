# model/_black.py

Black (1976) undiscounted prices and implied vols (numba). `implied_vol` is a numpy ufunc, so it broadcasts
over arrays and pandas columns. The inversion is Newton on sigma inside a
bisection bracket [1e-6, 20]; it returns nan when the price is outside the no-arbitrage bounds.
Verified in `tests/correctness/black_implied_vol.py`.
