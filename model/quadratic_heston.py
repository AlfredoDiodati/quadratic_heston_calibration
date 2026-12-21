"""Multi-factor approximation of the quadratic rough Heston model, Rosenbaum and Zhang (2022).

dS_t = S_t sqrt(V_t) dW_t,  V_t = a phi(Z_t - b) + c,  Z_t = sum_i c_i Z^i_t,
dZ^i_t = (-gamma_i Z^i_t - lambda Z_t) dt + eta sqrt(V_t) dW_t,  Z^i_0 = z_0^i.

omega = (lambda, eta, a, b, c) and z0 = (z_0^1, ..., z_0^n) are the calibrated quantities.
The kernel weights c_i and discount coefficients gamma_i depend only on alpha, n and x_star.
The spot is normalised to S_0 = 1 with zero rates, so the SPX forward is 1.

phi(x) = min(x^2, phi_cap^2) is the capped square of footnote 1, which keeps V bounded so that S is a
martingale and the Euler scheme cannot explode. The footnote caps only large positive x and does not give
the level; here both signs are capped, at phi_cap = 10, which exceeds |Z_0 - b| for every starting point of
the sampling box (at most 0.5 sum_i c_i + 0.5 = 9.7), so the cap never changes the initial variance.
The VIX formula below uses the uncapped square, so with the cap it is an approximation, biased upwards
when paths reach the cap within the 30-day window.
"""
import math

import numba
import numpy as np
from scipy.linalg import expm

from model._black import implied_vol, vega

PAPER_SPEC = {
    "alpha": 0.51,
    "n": 10,
    "x_star": 3.92,
    "phi_cap": 10.0,
    "dt": 0.001,
    "vix_window": 30 / 365,
    "maturities": np.array([0.03, 0.05, 0.07, 0.09]),
    "k_SPX": np.array([-0.15, -0.12, -0.1, -0.08, -0.05, -0.04, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.04, 0.05]),
    "k_VIX": np.array([-0.1, -0.05, -0.03, -0.01, 0.01, 0.03, 0.05, 0.07, 0.09, 0.11, 0.13, 0.15, 0.17, 0.19, 0.21]),
}

OMEGA_NAMES = ("lambda", "eta", "a", "b", "c")
# The paper's lower bound on c is 0.0001; it is lowered to 0.000001 because market calibrations sit on it.
OMEGA_BOUNDS = np.array([[0.5, 2.5], [1.0, 1.5], [0.1, 0.6], [0.01, 0.5], [0.000001, 0.03]])
Z0_BOUNDS = np.array([-0.5, 0.5])


def kernel(alpha, n, x_star):
    """Geometric partition of Abi Jaber (2019), Appendix A: K^n(t) = sum_i c_i exp(-gamma_i t)."""
    i = np.arange(1, n + 1)
    c_i = (
        x_star ** ((1 - alpha) * (i - n / 2)) * (1 - x_star ** (alpha - 1))
        / ((1 - alpha) * math.gamma(alpha) * math.gamma(1 - alpha))
    )
    gamma_i = (
        (1 - alpha) * x_star ** (i - 1 - n / 2) * (x_star ** (2 - alpha) - 1)
        / ((2 - alpha) * (x_star ** (1 - alpha) - 1))
    )
    return c_i, gamma_i


@numba.njit(parallel=True, cache=True)
def _euler(omega, z0, c_i, gamma_i, phi_cap, dt, dW, record_steps):
    """Explicit-implicit Euler scheme (A.1); records S and the factors Z^i at record_steps."""
    lambda_, eta, a, b, c = omega[0], omega[1], omega[2], omega[3], omega[4]
    n_paths, n_steps = dW.shape
    n = z0.shape[0]
    n_record = record_steps.shape[0]
    S_record = np.empty((n_paths, n_record))
    Z_record = np.empty((n_paths, n_record, n))
    for p in numba.prange(n_paths):
        S = 1.0
        Z_i = z0.copy()
        r = 0
        for k in range(n_steps):
            Z = 0.0
            for i in range(n):
                Z += c_i[i] * Z_i[i]
            V = a * min((Z - b) ** 2, phi_cap ** 2) + c
            sqrt_V_dW = math.sqrt(V) * dW[p, k]
            S = S + S * sqrt_V_dW
            for i in range(n):
                Z_i[i] = (Z_i[i] - lambda_ * Z * dt + eta * sqrt_V_dW) / (1.0 + gamma_i[i] * dt)
            if r < n_record and k + 1 == record_steps[r]:
                S_record[p, r] = S
                for i in range(n):
                    Z_record[p, r, i] = Z_i[i]
                r += 1
    return S_record, Z_record


def _record_steps_and_increments(record_times, dt, n_paths, seed):
    """Indices of record_times on the time grid and Brownian increments dW of shape (n_paths, last index)."""
    record_times = np.asarray(record_times, float)
    record_steps = np.rint(record_times / dt).astype(np.int64)
    assert np.allclose(record_steps * dt, record_times), "record times must lie on the time grid"
    dW = np.random.default_rng(seed).standard_normal((n_paths, record_steps[-1])) * math.sqrt(dt)
    return record_steps, dW


def simulate(omega, z0, spec, n_paths, seed, record_times=None):
    """Simulates n_paths paths and returns S and the factors Z^i at record_times (default: spec maturities)."""
    record_times = spec["maturities"] if record_times is None else record_times
    record_steps, dW = _record_steps_and_increments(record_times, spec["dt"], n_paths, seed)
    c_i, gamma_i = kernel(spec["alpha"], spec["n"], spec["x_star"])
    S, Z_i = _euler(np.asarray(omega, float), np.asarray(z0, float), c_i, gamma_i, spec["phi_cap"], spec["dt"], dW, record_steps)
    return {"S": S, "Z_i": Z_i}


@numba.njit(parallel=True, cache=True)
def _euler_pathwise(omega, X0, c_i, gamma_i, phi_cap, dt, dW, record_steps):
    """Scheme (A.1) from a different initial state per path, X0[p] = (S_0, Z^1_0, ..., Z^n_0), with the
    pathwise derivatives dS / dX0 propagated forward through the same recursion (Section 4.1)."""
    lambda_, eta, a, b, c = omega[0], omega[1], omega[2], omega[3], omega[4]
    n_paths, n_steps = dW.shape
    n = c_i.shape[0]
    d = n + 1
    n_record = record_steps.shape[0]
    S_record = np.empty((n_paths, n_record))
    dS_record = np.empty((n_paths, n_record, d))
    for p in numba.prange(n_paths):
        S = X0[p, 0]
        Z_i = X0[p, 1:].copy()
        dS = np.zeros(d)
        dS[0] = 1.0
        dZ_i = np.zeros((n, d))
        for i in range(n):
            dZ_i[i, i + 1] = 1.0
        dZ = np.empty(d)
        r = 0
        for k in range(n_steps):
            Z = 0.0
            for i in range(n):
                Z += c_i[i] * Z_i[i]
            for j in range(d):
                dZ[j] = 0.0
                for i in range(n):
                    dZ[j] += c_i[i] * dZ_i[i, j]
            V = a * min((Z - b) ** 2, phi_cap ** 2) + c
            sqrt_V = math.sqrt(V)
            dW_k = dW[p, k]
            # d sqrt(V) / dZ times dW; zero where the square is capped
            sensitivity = a * (Z - b) / sqrt_V * dW_k if (Z - b) ** 2 < phi_cap ** 2 else 0.0
            for j in range(d):
                dS[j] = (1.0 + sqrt_V * dW_k) * dS[j] + S * sensitivity * dZ[j]
            S = S + S * sqrt_V * dW_k
            for i in range(n):
                shrink = 1.0 / (1.0 + gamma_i[i] * dt)
                for j in range(d):
                    dZ_i[i, j] = (dZ_i[i, j] - lambda_ * dt * dZ[j] + eta * sensitivity * dZ[j]) * shrink
                Z_i[i] = (Z_i[i] - lambda_ * Z * dt + eta * sqrt_V * dW_k) * shrink
            if r < n_record and k + 1 == record_steps[r]:
                S_record[p, r] = S
                for j in range(d):
                    dS_record[p, r, j] = dS[j]
                r += 1
    return S_record, dS_record


def simulate_pathwise(omega, X0, spec, seed, record_times):
    """S at record_times and its pathwise derivatives with respect to X0 = (S_0, Z^1_0, ..., Z^n_0), one path per row of X0."""
    X0 = np.asarray(X0, float)
    record_steps, dW = _record_steps_and_increments(record_times, spec["dt"], X0.shape[0], seed)
    c_i, gamma_i = kernel(spec["alpha"], spec["n"], spec["x_star"])
    S, dS_dX0 = _euler_pathwise(np.asarray(omega, float), X0, c_i, gamma_i, spec["phi_cap"], spec["dt"], dW, record_steps)
    return {"S": S, "dS_dX0": dS_dX0}


def vix_coefficients(omega, spec):
    """VIX_t^2 = constant + linear . Z_t + Z_t' quadratic Z_t, with Z_t the vector of factors Z^i_t.

    VIX_t^2 = (1 / Delta) int_t^{t + Delta} E[V_s | F_t] ds. The model is a polynomial diffusion:
    the drift of Z^i is linear and the squared diffusion eta^2 V is quadratic in the factors, so the
    first and second conditional moments of the factors solve a closed linear ODE y' = G y with
    y = (1, E[Z^i], E[Z^i Z^j]). Integrating exp(G s) over [0, Delta] gives VIX^2 exactly.
    VIX is returned as a decimal annualised volatility (0.2 rather than 20).
    """
    lambda_, eta, a, b, c = omega
    c_i, gamma_i = kernel(spec["alpha"], spec["n"], spec["x_star"])
    n = c_i.shape[0]
    drift = -np.diag(gamma_i) - lambda_ * np.outer(np.ones(n), c_i)
    d = 1 + n + n * n
    expected_V = np.zeros(d)
    expected_V[0] = a * b * b + c
    expected_V[1:1 + n] = -2 * a * b * c_i
    expected_V[1 + n:] = a * np.outer(c_i, c_i).ravel()
    G = np.zeros((d, d))
    G[1:1 + n, 1:1 + n] = drift
    G[1 + n:, 1 + n:] = np.kron(drift, np.eye(n)) + np.kron(np.eye(n), drift)
    G[1 + n:, :] += eta ** 2 * expected_V[None, :]
    window = spec["vix_window"]
    augmented = np.zeros((2 * d, 2 * d))
    augmented[:d, :d] = G * window
    augmented[:d, d:] = np.eye(d) * window
    integral = expm(augmented)[:d, d:]
    u = integral.T @ expected_V / window
    quadratic = u[1 + n:].reshape(n, n)
    return {"constant": u[0], "linear": u[1:1 + n], "quadratic": 0.5 * (quadratic + quadratic.T)}


def vix(Z_i, coefficients):
    vix_squared = (
        coefficients["constant"] + Z_i @ coefficients["linear"]
        + np.einsum("...i,ij,...j->...", Z_i, coefficients["quadratic"], Z_i)
    )
    return np.sqrt(vix_squared)


def _otm_surface(X_T, F, log_strikes, maturities):
    """Monte-Carlo out-of-the-money prices, implied vols and half 95% confidence intervals of implied vols.

    X_T has shape (n_paths, n_maturities); puts below the forward, calls at and above it.
    """
    strikes = F[:, None] * np.exp(log_strikes)[None, :]
    is_call = np.broadcast_to(log_strikes >= 0, strikes.shape)
    payoff = np.where(is_call[None], X_T[:, :, None] - strikes[None], strikes[None] - X_T[:, :, None])
    payoff = np.maximum(payoff, 0.0)
    price = payoff.mean(axis=0)
    price_half_ci = 1.96 * payoff.std(axis=0) / math.sqrt(X_T.shape[0])
    T = np.broadcast_to(maturities[:, None], strikes.shape)
    F_grid = np.broadcast_to(F[:, None], strikes.shape)
    iv = implied_vol(price, F_grid, strikes, T, is_call)
    iv_half_ci = price_half_ci / vega(F_grid, strikes, T, iv)
    return iv, iv_half_ci


def implied_vol_surfaces(omega, z0, spec, n_paths, seed):
    """Monte-Carlo IVS_SPX and IVS_VIX on the spec grid, each of shape (n_maturities, n_strikes).

    SPX strikes are exp(k) times the forward 1; VIX strikes are exp(k) times the VIX future E[VIX_T].
    """
    paths = simulate(omega, z0, spec, n_paths, seed)
    vix_T = vix(paths["Z_i"], vix_coefficients(omega, spec))
    vix_future = vix_T.mean(axis=0)
    iv_spx, ci_spx = _otm_surface(paths["S"], np.ones(len(spec["maturities"])), spec["k_SPX"], spec["maturities"])
    iv_vix, ci_vix = _otm_surface(vix_T, vix_future, spec["k_VIX"], spec["maturities"])
    return {"iv_spx": iv_spx, "iv_vix": iv_vix, "half_ci_spx": ci_spx, "half_ci_vix": ci_vix, "vix_future": vix_future}
