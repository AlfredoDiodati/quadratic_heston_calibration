"""Market IVS_SPX and IVS_VIX on the paper's grid of log-moneyness k and maturities T.

Among expiry slices with T in [0.008, 0.2] and at least 5 quotes, the two that bracket each grid maturity
(or the nearest one, outside their range) are fitted by raw SVI (Gatheral and Jacquier 2014)
on mid total variance w(k) = iv_mid^2 T:
w(k) = a + b (rho (k - m) + sqrt((k - m)^2 + sigma^2)),
by least squares over k in [-0.3, 0.1] for SPX and [-0.3, 0.6] for VIX, best of three starting points.
This is the raw SVI fit only; the calendar and butterfly no-arbitrage conditions of that paper are not imposed.
On the grid, total variance is interpolated linearly in T between the two bracketing slices at the same k;
outside the range of the fitted slices the implied vol of the nearest slice is held flat in T.
For VIX, k is log-moneyness against the VIX future of the slice, which is also what the model uses.

Run from the project root: python -m empirical.surface
"""
import pathlib

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from model.quadratic_heston import PAPER_SPEC

FIT_RANGE = {"spx": (-0.3, 0.1), "vix": (-0.3, 0.6)}
GRID_K = {"spx": PAPER_SPEC["k_SPX"], "vix": PAPER_SPEC["k_VIX"]}
LOWER = np.array([-1.0, 0.0, -0.999, -1.0, 1e-4])
UPPER = np.array([1.0, 10.0, 0.999, 1.0, 2.0])


def svi(k, a, b, rho, m, sigma):
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + sigma ** 2))


def fit_slice(k, w):
    best = None
    for rho0, sigma0 in ((-0.5, 0.1), (0.0, 0.05), (0.5, 0.2)):
        x0 = np.clip(np.array([0.5 * w.min(), 0.1, rho0, 0.0, sigma0]), LOWER + 1e-6, UPPER - 1e-6)
        result = least_squares(lambda x: svi(k, *x) - w, x0, bounds=(LOWER, UPPER))
        if best is None or result.cost < best.cost:
            best = result
    return best.x


def bracketing(T_available, maturities):
    """Indices of the expiries that bracket each grid maturity, or the nearest one outside their range."""
    chosen = set()
    for T in maturities:
        above = np.searchsorted(T_available, T)
        chosen.update(j for j in (above - 1, above) if 0 <= j < len(T_available))
    return sorted(chosen)


def slices(options, market):
    low, high = FIT_RANGE[market]
    options = options[(options["k"] >= low) & (options["k"] <= high) & (options["T"] >= 0.008) & (options["T"] <= 0.2)]
    counts = options.groupby(["date", "expiry"]).agg(T=("T", "first"), n=("k", "size")).reset_index()
    counts = counts[counts["n"] >= 5].sort_values(["date", "T"])
    needed = pd.concat([day.iloc[bracketing(day["T"].to_numpy(), PAPER_SPEC["maturities"])] for _, day in counts.groupby("date")])
    options = options.merge(needed[["date", "expiry"]], on=["date", "expiry"])
    rows = []
    for (date, expiry), group in options.groupby(["date", "expiry"]):
        T = group["T"].iloc[0]
        w = group["iv_mid"].to_numpy() ** 2 * T
        x = fit_slice(group["k"].to_numpy(), w)
        fitted_iv = np.sqrt(np.maximum(svi(group["k"].to_numpy(), *x), 0) / T)
        rows.append({
            "date": date, "expiry": expiry, "T": T, "F": group["F"].iloc[0], "n_quotes": len(group),
            "a": x[0], "b": x[1], "rho": x[2], "m": x[3], "sigma": x[4],
            "rmse_iv": np.sqrt(np.mean((fitted_iv - group["iv_mid"]) ** 2)),
            "share_inside_bid_ask": np.mean((fitted_iv >= group["iv_bid"]) & (fitted_iv <= group["iv_ask"])),
        })
    return pd.DataFrame(rows)


def grid(day_slices, k_grid, maturities):
    """Implied vols on maturities x k_grid from the SVI slices of one date."""
    day_slices = day_slices.sort_values("T")
    T_slices = day_slices["T"].to_numpy()
    w_slices = np.array([svi(k_grid, *row) for row in day_slices[["a", "b", "rho", "m", "sigma"]].to_numpy()])
    w_slices = np.maximum(w_slices, 1e-10)
    iv = np.empty((len(maturities), len(k_grid)))
    for t, T in enumerate(maturities):
        if T <= T_slices[0]:
            iv[t] = np.sqrt(w_slices[0] / T_slices[0])
        elif T >= T_slices[-1]:
            iv[t] = np.sqrt(w_slices[-1] / T_slices[-1])
        else:
            j = np.searchsorted(T_slices, T)
            weight = (T - T_slices[j - 1]) / (T_slices[j] - T_slices[j - 1])
            iv[t] = np.sqrt(((1 - weight) * w_slices[j - 1] + weight * w_slices[j]) / T)
    return iv


def main():
    cleaned = pathlib.Path("data/cleaned")
    lines = []
    grids = []
    for market in ("spx", "vix"):
        fitted = slices(pd.read_parquet(cleaned / f"{market}_options.parquet"), market)
        fitted.to_parquet(cleaned / f"{market}_svi_slices.parquet")
        lines.append(
            f"{market.upper()}: {len(fitted)} SVI slices, median {fitted.groupby('date').size().median():.0f} per date, "
            f"median fit RMSE in implied vol {fitted['rmse_iv'].median():.4f}, "
            f"median share of fitted vols inside the bid-ask interval {fitted['share_inside_bid_ask'].median():.1%}"
        )
        for date, day_slices in fitted.groupby("date"):
            iv = grid(day_slices, GRID_K[market], PAPER_SPEC["maturities"])
            T_mesh, k_mesh = np.meshgrid(PAPER_SPEC["maturities"], GRID_K[market], indexing="ij")
            grids.append(pd.DataFrame({"date": date, "market": market, "T": T_mesh.ravel(), "k": k_mesh.ravel(), "iv": iv.ravel()}))
    surface = pd.concat(grids, ignore_index=True)
    complete_dates = surface.groupby("date")["market"].nunique()
    surface = surface[surface["date"].isin(complete_dates[complete_dates == 2].index)]
    surface.to_parquet(cleaned / "ivs_grid.parquet")
    lines.append(f"dates with both surfaces: {surface['date'].nunique()}")
    pathlib.Path("out/empirical/surface_report.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
