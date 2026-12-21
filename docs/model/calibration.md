# model/calibration.py

- `mtp_calibrator(network_spx, network_vix, bounds)`: returns a function solving (3.1) by scipy L-BFGS-B in
  the scaled cube [-1, 1]^15, with gradients from JAX. Reports convergence, the projected gradient norm,
  the number of iterations and the RMSE of both surfaces. Missing grid points (nan) are left out.
- `ptm_calibrate(network_ptm, iv_spx, iv_vix, bounds)`: PtM estimate, clipped to the box.
