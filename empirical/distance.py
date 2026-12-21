"""Is each 2020 market surface pair inside the region covered by the simulated training surfaces?

Distance between two surfaces: RMSE in implied vol over the grid points where both are present (simulated
points are missing when not invertible or when their Monte-Carlo half interval exceeds 20% of the vol).
For each market date: the nearest training draw for IVS_SPX alone, for IVS_VIX alone, and jointly, where the
joint distance is the calibration objective (3.1), the sum of squared errors over both surfaces; the joint
nearest draw is reported by its SPX and VIX RMSE. The nearest joint draw is the best fit any training draw
achieves, so it bounds what the networks could reach if they were exact.
Reference: the same distances for the 500 simulated test surfaces, which come from inside the training region.
Features located in the simulated distribution (percentile of the market value among training draws):
SPX at-the-money vol at T = 0.03, SPX skew iv(k = -0.05) - iv(k = 0.05) at T = 0.03, SPX term slope
iv(k = 0, T = 0.09) - iv(k = 0, T = 0.03), VIX at-the-money vol (mean of k = -0.01 and 0.01) at T = 0.03,
VIX skew iv(k = 0.21) - iv(k = -0.1) at T = 0.03.

Run from the project root: python -m empirical.distance --scale toy
"""
import argparse
import pathlib

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from montecarlo import _dataset


def nearest(target_spx, target_vix, train):
    """Nearest training draws to one surface pair: SPX RMSE, VIX RMSE, joint (spx, vix) RMSE at the joint argmin."""
    mse_spx = np.nanmean((train["iv_spx"] - target_spx) ** 2, axis=1)
    mse_vix = np.nanmean((train["iv_vix"] - target_vix) ** 2, axis=1)
    joint = np.argmin(np.nan_to_num(mse_spx, nan=np.inf) + np.nan_to_num(mse_vix, nan=np.inf))
    return np.sqrt([np.nanmin(mse_spx), np.nanmin(mse_vix), mse_spx[joint], mse_vix[joint]])


def features(iv_spx, iv_vix, spec):
    n_k_spx, n_k_vix = len(spec["k_SPX"]), len(spec["k_VIX"])
    k_spx, k_vix = list(np.round(spec["k_SPX"], 2)), list(np.round(spec["k_VIX"], 2))
    spx = iv_spx.reshape(len(iv_spx), len(spec["maturities"]), n_k_spx)
    vix = iv_vix.reshape(len(iv_vix), len(spec["maturities"]), n_k_vix)
    atm = k_spx.index(0.0)
    return {
        "SPX at-the-money vol, T 0.03": spx[:, 0, atm],
        "SPX skew iv(-0.05) - iv(0.05), T 0.03": spx[:, 0, k_spx.index(-0.05)] - spx[:, 0, k_spx.index(0.05)],
        "SPX term slope at the money, T 0.09 - T 0.03": spx[:, -1, atm] - spx[:, 0, atm],
        "VIX at-the-money vol, T 0.03": 0.5 * (vix[:, 0, k_vix.index(-0.01)] + vix[:, 0, k_vix.index(0.01)]),
        "VIX skew iv(0.21) - iv(-0.1), T 0.03": vix[:, 0, k_vix.index(0.21)] - vix[:, 0, k_vix.index(-0.1)],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", default="toy")
    args = parser.parse_args()
    spec = _dataset.load_spec(args.scale)
    train, test = _dataset.load(args.scale, "train"), _dataset.load(args.scale, "test")
    out_dir = pathlib.Path("out/empirical") / args.scale / "distance"
    out_dir.mkdir(parents=True, exist_ok=True)

    surface = pd.read_parquet("data/cleaned/ivs_grid.parquet").sort_values(["date", "market", "T", "k"])
    dates = sorted(surface["date"].unique())
    market_spx = np.array([surface.loc[(surface["date"] == d) & (surface["market"] == "spx"), "iv"].to_numpy() for d in dates])
    market_vix = np.array([surface.loc[(surface["date"] == d) & (surface["market"] == "vix"), "iv"].to_numpy() for d in dates])
    market = np.array([nearest(market_spx[j], market_vix[j], train) for j in range(len(dates))])
    reference = np.array([nearest(test["iv_spx"][j], test["iv_vix"][j], train) for j in range(len(test["theta"]))])

    calibrated = pd.read_csv(pathlib.Path("out/empirical") / args.scale / "calibrated_parameters.csv", parse_dates=["date"]).set_index("date")
    table = pd.DataFrame(market, columns=["nearest_spx", "nearest_vix", "joint_spx", "joint_vix"], index=pd.DatetimeIndex(dates, name="date"))
    table["calibrated_rmse_spx"] = calibrated["rmse_spx"]
    table["calibrated_rmse_vix"] = calibrated["rmse_vix"]
    table.to_csv(out_dir / "nearest_training_draw.csv")

    lines = [
        f"scale {args.scale}: {len(dates)} market dates against {len(train['theta'])} training draws; reference: {len(test['theta'])} simulated test draws",
        "median RMSE to the nearest training draw (market | simulated test reference):",
    ]
    labels = ["SPX alone", "VIX alone", "joint, SPX part", "joint, VIX part"]
    for column, label in enumerate(labels):
        lines.append(f"  {label}: {np.median(market[:, column]):.4f} | {np.median(reference[:, column]):.4f}")
    lines.append(
        f"share of market dates whose joint nearest distance exceeds the 99% quantile of the reference: "
        f"SPX part {np.mean(market[:, 2] > np.quantile(reference[:, 2], 0.99)):.0%}, VIX part {np.mean(market[:, 3] > np.quantile(reference[:, 3], 0.99)):.0%}"
    )
    lines.append(
        f"median calibrated MtP RMSE on the same dates: SPX {table['calibrated_rmse_spx'].median():.4f}, VIX {table['calibrated_rmse_vix'].median():.4f}"
    )
    lines.append("percentile of the market feature among training draws (median over dates, 10% and 90% quantiles over dates):")
    simulated = features(train["iv_spx"], train["iv_vix"], spec)
    observed = features(market_spx, market_vix, spec)
    for name in simulated:
        values = simulated[name][np.isfinite(simulated[name])]
        percentile = np.array([np.mean(values < x) for x in observed[name]]) * 100
        lines.append(
            f"  {name}: market median {np.median(observed[name]):.3f}, training median {np.median(values):.3f}; "
            f"percentile {np.median(percentile):.0f} ({np.quantile(percentile, 0.1):.0f} to {np.quantile(percentile, 0.9):.0f})"
        )
    (out_dir / "distance_report.txt").write_text("\n".join(lines) + "\n")

    figure = make_subplots(rows=1, cols=2, subplot_titles=("SPX part of the joint nearest distance", "VIX part of the joint nearest distance"))
    for column in (1, 2):
        for values, name, color in ((reference[:, column + 1], "simulated test draws", "#1f77b4"), (market[:, column + 1], "2020 market dates", "#d62728")):
            figure.add_trace(go.Histogram(x=values, histnorm="probability density", name=name, marker_color=color, opacity=0.6, showlegend=column == 1), row=1, col=column)
    figure.update_layout(barmode="overlay", title="RMSE in implied vol to the nearest training surface pair")
    figure.write_html(out_dir / "nearest_distance.html")

    names = list(simulated)
    figure = make_subplots(rows=1, cols=2, subplot_titles=("SPX level and skew, T 0.03", "SPX level and VIX level, T 0.03"))
    for column, (x_name, y_name) in enumerate(((names[0], names[1]), (names[0], names[3])), start=1):
        figure.add_trace(go.Scattergl(x=simulated[x_name], y=simulated[y_name], mode="markers", marker={"size": 3, "color": "#9ecae1"}, name="training draws", showlegend=column == 1), row=1, col=column)
        figure.add_trace(go.Scattergl(x=observed[x_name], y=observed[y_name], mode="markers", marker={"size": 5, "color": "#d62728"}, name="2020 market dates", showlegend=column == 1), row=1, col=column)
        figure.update_xaxes(title_text=x_name, row=1, col=column)
        figure.update_yaxes(title_text=y_name, row=1, col=column)
    figure.update_layout(title="Market surfaces against the simulated training surfaces")
    figure.write_html(out_dir / "features.html")


if __name__ == "__main__":
    main()
