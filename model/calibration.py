"""Calibration of Section 3.3 with trained networks (JAX for the networks and gradients, scipy for L-BFGS-B).

MtP, equation (3.1): (omega_hat, z0_hat) = argmin over the sampling box of
||NN_SPX(omega, z0) - IVS_SPX||^2 + ||NN_VIX(omega, z0) - IVS_VIX||^2, equal weight on every grid point.
Grid points where the target is missing (nan) are left out of the sum.
The search runs in the scaled coordinates u in [-1, 1]^15, where the box is the unit cube.
PtM: the network maps the two surfaces directly to (omega, z0); the output is clipped to the box.
"""
import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from model.network import apply, unscale_inputs

jax.config.update("jax_enable_x64", True)


def predict_surface(network, u):
    """Implied vols predicted by an MtP network at scaled parameters u, in implied-vol units."""
    scaler = network["scaler"]
    return apply(network["params"], u) * scaler["output_std"] + scaler["output_mean"]


def mtp_calibrator(network_spx, network_vix, bounds, max_iterations=2000):
    """Returns calibrate(iv_spx, iv_vix, u0=None) solving (3.1); the objective is compiled once."""

    def _objective(u, target_spx, mask_spx, target_vix, mask_vix):
        residual_spx = jnp.where(mask_spx, predict_surface(network_spx, u) - target_spx, 0.0)
        residual_vix = jnp.where(mask_vix, predict_surface(network_vix, u) - target_vix, 0.0)
        return jnp.sum(residual_spx ** 2) + jnp.sum(residual_vix ** 2)

    value_and_grad = jax.jit(jax.value_and_grad(_objective))

    def calibrate(iv_spx, iv_vix, u0=None):
        iv_spx, iv_vix = np.ravel(iv_spx), np.ravel(iv_vix)
        mask_spx, mask_vix = np.isfinite(iv_spx), np.isfinite(iv_vix)
        targets = (np.nan_to_num(iv_spx), mask_spx, np.nan_to_num(iv_vix), mask_vix)
        u0 = np.zeros(bounds.shape[0]) if u0 is None else np.asarray(u0, float)

        def fun(u):
            value, gradient = value_and_grad(u, *targets)
            return float(value), np.asarray(gradient)

        result = minimize(fun, u0, jac=True, method="L-BFGS-B", bounds=[(-1.0, 1.0)] * bounds.shape[0], options={"maxiter": max_iterations})
        _, gradient = fun(result.x)
        projected_gradient = result.x - np.clip(result.x - gradient, -1.0, 1.0)
        error_spx = np.asarray(predict_surface(network_spx, result.x)) - iv_spx
        error_vix = np.asarray(predict_surface(network_vix, result.x)) - iv_vix
        return {
            "theta": unscale_inputs(result.x, bounds),
            "objective": float(result.fun),
            "rmse_spx": float(np.sqrt(np.mean(error_spx[mask_spx] ** 2))),
            "rmse_vix": float(np.sqrt(np.mean(error_vix[mask_vix] ** 2))),
            "converged": bool(result.success),
            "projected_gradient_norm": float(np.linalg.norm(projected_gradient)),
            "n_iterations": int(result.nit),
        }

    return calibrate


def ptm_calibrate(network_ptm, iv_spx, iv_vix, bounds):
    """PtM estimate for a batch of surfaces of shape (n, n_maturities * n_strikes) each."""
    scaler = network_ptm["scaler"]
    x = (np.hstack([iv_spx, iv_vix]) - scaler["input_mean"]) / scaler["input_std"]
    u = np.clip(np.asarray(apply(network_ptm["params"], x)), -1.0, 1.0)
    return unscale_inputs(u, bounds)
