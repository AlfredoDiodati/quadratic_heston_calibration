# tests/correctness

- `kernel_weights.py`: c_i, gamma_i against Appendix A (gamma_10 = 542.32 reproduced exactly). The exact L2
  distance between K^n and K has no interior minimum in x_star; a discretised one on [0.001, 0.1] gives
  x_star close to Figure A.1 (4.31 against 3.92 for n = 10) but not equal, so the paper's 3.92 is used.
- `vix_moment_formula.py`: exact VIX^2 against nested Monte Carlo from fixed factor states.
- `black_implied_vol.py`: implied vol round trip.
- `simulation_martingale.py`: E[S_T] = 1 across the corners of the sampling box.
- `environment_check.py`: the environment imports and runs.

See "Discrepancies with the paper" in docs/README.md.
- `pathwise_derivatives.py`: pathwise derivatives dS_T / dX0 against finite differences on the same paths.
