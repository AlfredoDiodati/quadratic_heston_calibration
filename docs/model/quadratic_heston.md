# model/quadratic_heston.py

Simulator of the multi-factor quadratic rough Heston model (numba + numpy).

- `PAPER_SPEC`: alpha 0.51, n 10, x_star 3.92, phi_cap 10 (cap of the square in V, footnote 1), step 0.001, VIX window 30/365, the grid of maturities
  (0.03, 0.05, 0.07, 0.09) and log-moneyness strikes k_SPX (15 points) and k_VIX (15 points).
  The simulator and every estimator read the same spec.
- `OMEGA_BOUNDS`, `Z0_BOUNDS`: the sampling box of Section 3.1.
- `kernel(alpha, n, x_star)`: c_i and gamma_i of Appendix A.
- `simulate(omega, z0, spec, n_paths, seed, record_times)`: scheme (A.1) with V = a min((Z - b)^2, phi_cap^2) + c, S_0 = 1; returns S and the factors
  Z^i at the record times. Normals come from `numpy.random.default_rng(seed)`, so results do not depend on
  the number of threads.
- `vix_coefficients(omega, spec)` and `vix(Z_i, coefficients)`: VIX_T as an exact quadratic form in the
  factors at T. With y = (1, E[Z^i], E[Z^i Z^j]), dy/ds = G y where the drift of Z^i is
  -gamma_i Z^i - lambda Z and the Ito term adds eta^2 E[V] to every second moment;
  VIX^2 = (1 / Delta) w' (int_0^Delta exp(G s) ds) y_T, with w the coefficients of E[V] = a E[(Z - b)^2] + c.
  The integral is the top-right block of the exponential of the augmented matrix [[G Delta, I Delta], [0, 0]].
- `implied_vol_surfaces(omega, z0, spec, n_paths, seed)`: Monte-Carlo IVS_SPX and IVS_VIX on the spec grid,
  with half 95% intervals (price interval divided by vega).
- `simulate_pathwise(omega, X0, spec, seed, record_times)`: one path per initial state X0 = (S_0, Z^1_0, ..., Z^n_0),
  with the pathwise derivatives dS / dX0 propagated forward (zero sensitivity of V while the cap binds).
