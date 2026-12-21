"""Monte-Carlo smiles at calibrated parameters against market bid and ask implied vols (Figures 3.5, 3.6, C.4, C.5).

For each chosen date, the parameters calibrated by empirical/calibrate.py are simulated with 50,000 paths
(step 0.001, seed 11) and the smiles are computed at the four market expiries closest to the grid maturities
0.03, 0.05, 0.07, 0.09 (each expiry rounded to the 0.001 time grid of the simulator, at most half a day).
SPX log-moneyness is against the model forward 1 and the market parity forward; VIX log-moneyness is
against the model VIX future E[VIX_T] and the market parity forward of the VIX options.

Run from the project root: python -m empirical.fit_check --scale toy --dates 2020-01-15 2020-03-16
"""
import argparse
import pathlib

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from model.quadratic_heston import OMEGA_NAMES, PAPER_SPEC, implied_vol_surfaces
from montecarlo import _dataset

N_PATHS = 50_000
MODEL_K = {"spx": np.linspace(-0.15, 0.05, 41), "vix": np.linspace(-0.15, 0.3, 31)}


def nearest_expiries(day_options, targets):
    expiries = day_options.groupby("expiry")["T"].first()
    chosen = []
    for target in targets:
        candidates = expiries[~expiries.index.isin(chosen)]
        chosen.append((candidates - target).abs().idxmin())
    return expiries.loc[chosen].sort_values()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", default="toy")
    parser.add_argument("--dates", nargs="+", default=["2020-01-15", "2020-03-16"])
    args = parser.parse_args()
    out_dir = pathlib.Path("out/empirical") / args.scale
    parameters = pd.read_csv(out_dir / "calibrated_parameters.csv", parse_dates=["date"]).set_index("date")
    options = {market: pd.read_parquet(f"data/cleaned/{market}_options.parquet") for market in ("spx", "vix")}
    lines = [f"Monte Carlo with {N_PATHS} paths at the calibrated parameters against market quotes inside the plotted k range, model interpolated linearly in k"]

    for date in pd.to_datetime(args.dates):
        theta = parameters.loc[date, _dataset.theta_names(_dataset.load_spec(args.scale))].to_numpy(float)
        omega, z0 = theta[:len(OMEGA_NAMES)], theta[len(OMEGA_NAMES):]
        for market in ("spx", "vix"):
            day = options[market][options[market]["date"] == date]
            expiries = nearest_expiries(day, PAPER_SPEC["maturities"])
            maturities = np.maximum(np.round(expiries.to_numpy(), 3), 0.001)
            spec = PAPER_SPEC | {"maturities": maturities, "k_SPX": MODEL_K["spx"], "k_VIX": MODEL_K["vix"]}
            model = implied_vol_surfaces(omega, z0, spec, N_PATHS, seed=11)[f"iv_{market}"]
            figure = make_subplots(rows=2, cols=2, subplot_titles=[f"expiry {e.date()}, T = {T:.3f}" for e, T in expiries.items()])
            for j, (expiry, T) in enumerate(expiries.items()):
                quotes = day[day["expiry"] == expiry]
                quotes = quotes[(quotes["k"] >= MODEL_K[market][0] - 0.05) & (quotes["k"] <= MODEL_K[market][-1] + 0.05)]
                position = {"row": j // 2 + 1, "col": j % 2 + 1}
                figure.add_trace(go.Scatter(x=quotes["k"], y=quotes["iv_bid"], mode="markers", marker={"color": "red", "symbol": "x", "size": 5}, name="bid", showlegend=j == 0), **position)
                figure.add_trace(go.Scatter(x=quotes["k"], y=quotes["iv_ask"], mode="markers", marker={"color": "blue", "symbol": "x", "size": 5}, name="ask", showlegend=j == 0), **position)
                figure.add_trace(go.Scatter(x=MODEL_K[market], y=model[j], line={"color": "green"}, name="model, Monte Carlo", showlegend=j == 0), **position)
                inside_range = quotes[(quotes["k"] >= MODEL_K[market][0]) & (quotes["k"] <= MODEL_K[market][-1])]
                model_at_quotes = np.interp(inside_range["k"], MODEL_K[market], model[j])
                lines.append(
                    f"{date.date()} {market.upper()} expiry {expiry.date()} (T {T:.3f}): {len(inside_range)} quotes, RMSE against mid "
                    f"{np.sqrt(np.nanmean((model_at_quotes - inside_range['iv_mid']) ** 2)):.4f}, share inside bid-ask "
                    f"{np.mean((model_at_quotes >= inside_range['iv_bid']) & (model_at_quotes <= inside_range['iv_ask'])):.0%}"
                )
            figure.update_xaxes(title_text="log-moneyness k")
            figure.update_layout(title=f"{market.upper()} implied vols on {date.date()}: market bid and ask against the calibrated model, {N_PATHS} paths")
            figure.write_html(out_dir / f"fit_check_{market}_{date.date()}.html")
    (out_dir / "fit_check_report.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
