"""Black (1976) prices and implied volatilities on a forward, undiscounted.

Used for both SPX options (forward = index forward) and VIX options (forward = VIX future).
"""
import math

import numba
import numpy as np


@numba.njit(cache=True)
def _norm_cdf(x):
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


@numba.njit(cache=True)
def _norm_pdf(x):
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


@numba.njit(cache=True)
def black_price(F, K, T, sigma, is_call):
    total_vol = sigma * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * total_vol * total_vol) / total_vol
    d2 = d1 - total_vol
    if is_call:
        return F * _norm_cdf(d1) - K * _norm_cdf(d2)
    return K * _norm_cdf(-d2) - F * _norm_cdf(-d1)


@numba.njit(cache=True)
def black_vega(F, K, T, sigma):
    total_vol = sigma * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * total_vol * total_vol) / total_vol
    return F * _norm_pdf(d1) * math.sqrt(T)


@numba.vectorize(["float64(float64, float64, float64, float64, boolean)"], cache=True)
def implied_vol(price, F, K, T, is_call):
    """Black implied volatility, broadcasting over all arguments (a numpy ufunc).

    Newton steps on sigma, falling back to bisection whenever Newton leaves the bracket.
    Returns nan when the price violates the no-arbitrage bounds, since no volatility matches it.
    """
    if not (price > 0.0) or not (F > 0.0) or not (K > 0.0) or not (T > 0.0):
        return np.nan
    intrinsic = max(F - K, 0.0) if is_call else max(K - F, 0.0)
    upper_bound = F if is_call else K
    if price <= intrinsic or price >= upper_bound:
        return np.nan
    low, high = 1e-6, 20.0
    sigma = 0.3
    for _ in range(100):
        difference = black_price(F, K, T, sigma, is_call) - price
        if abs(difference) < 1e-14 * max(price, 1e-300) + 1e-16:
            return sigma
        if difference > 0.0:
            high = sigma
        else:
            low = sigma
        vega = black_vega(F, K, T, sigma)
        candidate = sigma - difference / vega if vega > 0.0 else -1.0
        if candidate <= low or candidate >= high:
            candidate = 0.5 * (low + high)
        if abs(candidate - sigma) < 1e-12:
            return candidate
        sigma = candidate
    return sigma


def vega(F, K, T, sigma):
    """Black vega with numpy broadcasting; the Monte-Carlo confidence intervals of implied vols use it."""
    total_vol = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * total_vol ** 2) / total_vol
    return F * np.exp(-0.5 * d1 ** 2) / np.sqrt(2 * np.pi) * np.sqrt(T)
