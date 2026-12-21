"""Wall time of one Monte-Carlo surface pair (IVS_SPX and IVS_VIX) for one parameter draw.

Times implied_vol_surfaces at omega = centre of the sampling box, z0 = 0, step 0.001 (90 steps),
for 10,000 and 50,000 paths, all available threads, after one warm-up call that triggers compilation.
Reports the median and min over 7 repetitions, and the split between simulation and the rest.

Run from the project root: python -m tests.performance.surface_generation_speed
"""
import pathlib
import time

import numpy as np

from model.quadratic_heston import OMEGA_BOUNDS, PAPER_SPEC, implied_vol_surfaces, simulate

OUT_DIR = pathlib.Path("out/tests/performance")
OUT_DIR.mkdir(parents=True, exist_ok=True)

omega = OMEGA_BOUNDS.mean(axis=1)
z0 = np.zeros(10)
implied_vol_surfaces(omega, z0, PAPER_SPEC, 1000, seed=0)
lines = []
for n_paths in (10_000, 50_000):
    total, simulation = [], []
    for repetition in range(7):
        start = time.perf_counter()
        simulate(omega, z0, PAPER_SPEC, n_paths, seed=repetition)
        simulation.append(time.perf_counter() - start)
        start = time.perf_counter()
        implied_vol_surfaces(omega, z0, PAPER_SPEC, n_paths, seed=repetition)
        total.append(time.perf_counter() - start)
    lines.append(
        f"{n_paths} paths: surfaces median {np.median(total) * 1e3:.1f} ms (min {np.min(total) * 1e3:.1f}), "
        f"of which simulation median {np.median(simulation) * 1e3:.1f} ms"
    )
(OUT_DIR / "surface_generation_speed_report.txt").write_text("\n".join(lines) + "\n")
