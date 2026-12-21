"""Hedging ratios and hedging P&L of Section 4 (JAX).

In the model dZ^i_t = (...) dt + eta dS_t / S_t, so a claim P_t(S_t, Z_t) is replicated by holding
delta_t = dP/dS + (eta / S) sum_i dP/dZ^i units of S, equation (4.2). Rates are zero, so the forward is the spot.

Method 1 prices a call by Black-Scholes at the implied vol of NN_SPX^MtP evaluated at (omega, Z_t):
linear in log-moneyness k = log(K / S) between grid strikes (flat outside them), linear in total variance
between grid maturities, and flat in implied vol below the shortest and above the longest grid maturity.
Method 2 prices it by NN_DML(S_t, Z_t), interpolated linearly in time to maturity between its output
maturities and flat outside them. Derivatives are exact derivatives of these approximations (autodiff).
"""
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.stats import norm

from model.calibration import predict_surface
from model.network import apply, scale_inputs

jax.config.update("jax_enable_x64", True)


def _d1(S, K, total_vol):
    return (jnp.log(S / K) + 0.5 * total_vol ** 2) / total_vol


def black_scholes_call(S, K, tau, sigma):
    total_vol = sigma * jnp.sqrt(tau)
    d1 = _d1(S, K, total_vol)
    return S * norm.cdf(d1) - K * norm.cdf(d1 - total_vol)


def black_scholes_delta(S, K, tau, sigma):
    return norm.cdf(_d1(S, K, sigma * jnp.sqrt(tau)))


def mtp_call_price(network_spx, bounds, omega, S, Z_i, K, tau, k_grid, maturities):
    u = scale_inputs(jnp.concatenate([omega, Z_i]), bounds)
    iv = predict_surface(network_spx, u).reshape(len(maturities), len(k_grid))
    iv_at_k = jax.vmap(lambda row: jnp.interp(jnp.log(K / S), k_grid, row))(iv)
    tau_clipped = jnp.clip(tau, maturities[0], maturities[-1])
    sigma = jnp.sqrt(jnp.interp(tau_clipped, maturities, iv_at_k ** 2 * maturities) / tau_clipped)
    return black_scholes_call(S, K, tau, sigma)


def dml_call_price(network_dml, S, Z_i, tau):
    scaler = network_dml["scaler"]
    x = scale_inputs(jnp.concatenate([jnp.atleast_1d(S), Z_i]), scaler["input_box"])
    prices = apply(network_dml["params"], x) * scaler["output_std"] + scaler["output_mean"]
    return jnp.interp(tau, scaler["maturities"], prices)


def mtp_delta(network_spx, bounds, omega, k_grid, maturities):
    """Returns delta(S, Z_i, K, tau) for method 1, vectorised over arrays of states."""
    def one(S, Z_i, K, tau):
        dP_dS, dP_dZ = jax.grad(mtp_call_price, argnums=(3, 4))(network_spx, bounds, omega, S, Z_i, K, tau, k_grid, maturities)
        return dP_dS + omega[1] / S * jnp.sum(dP_dZ)
    return jax.jit(jax.vmap(one, in_axes=(0, 0, None, 0)))


def dml_delta(network_dml, eta):
    """Returns delta(S, Z_i, tau) for method 2, vectorised over arrays of states."""
    def one(S, Z_i, tau):
        dP_dS, dP_dZ = jax.grad(dml_call_price, argnums=(1, 2))(network_dml, S, Z_i, tau)
        return dP_dS + eta / S * jnp.sum(dP_dZ)
    return jax.jit(jax.vmap(one, in_axes=(0, 0, 0)))


def hedging_gains(S, delta, rebalance_every):
    """J^delta at every time of the path grid, equation (4.3).

    S has shape (..., n_times) and delta (..., n_times - 1), the ratio computed at each grid time; the
    position is reset every rebalance_every grid steps and held in between.
    """
    S, delta = np.asarray(S), np.asarray(delta)
    steps = np.arange(S.shape[-1] - 1)
    held = delta[..., (steps // rebalance_every) * rebalance_every]
    gains = np.cumsum(held * np.diff(S, axis=-1), axis=-1)
    return np.concatenate([np.zeros(S.shape[:-1] + (1,)), gains], axis=-1)
