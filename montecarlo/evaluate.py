"""Pricing and calibration accuracy on the synthetic test set (Sections 3.2 and 3.3, Appendix C.1).

Pricing: the Monte-Carlo half 95% interval of each implied vol (Figures 3.2, C.1) against the error of
the MtP networks with respect to the Monte-Carlo implied vols (Figures 3.3, C.2), averaged over the test set.
Pricing uses every test draw, leaving out missing implied vols (not invertible, or Monte-Carlo half interval above 20% of the implied vol).
Calibration: every complete test surface pair is calibrated by PtM and by MtP (L-BFGS-B from the centre of the box).
NAE = |theta_hat - theta| / (theta_up - theta_low) per parameter (Figure C.3); RMSE of the surfaces
reconstructed by the MtP networks at the calibrated parameters (Figure 3.4).

Run from the project root: python -m montecarlo.evaluate --scale toy
"""
import argparse
import json
import pathlib

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from model import network
from model.calibration import mtp_calibrator, predict_surface, ptm_calibrate
from montecarlo import _dataset


def heatmap_pair(values_spx, values_vix, spec, title, path, percent=True):
    figure = make_subplots(rows=1, cols=2, subplot_titles=("SPX", "VIX"), horizontal_spacing=0.12)
    for column, (values, k) in enumerate(((values_spx, spec["k_SPX"]), (values_vix, spec["k_VIX"])), start=1):
        figure.add_trace(go.Heatmap(
            z=values.reshape(len(spec["maturities"]), -1) * (100 if percent else 1),
            x=[str(v) for v in k], y=[str(v) for v in spec["maturities"]], colorscale="Viridis",
            colorbar={"x": 0.44 if column == 1 else 1.0, "ticksuffix": "%" if percent else ""},
        ), row=1, col=column)
        figure.update_xaxes(title_text="log-moneyness k", row=1, col=column)
        figure.update_yaxes(title_text="maturity T", autorange="reversed", row=1, col=column)
    figure.update_layout(title=title)
    figure.write_html(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", default="toy")
    args = parser.parse_args()
    spec = _dataset.load_spec(args.scale)
    bounds = _dataset.bounds(spec)
    test = _dataset.load(args.scale, "test")
    net_dir = pathlib.Path("out/montecarlo/networks") / args.scale
    out_dir = pathlib.Path("out/montecarlo/evaluate") / args.scale
    out_dir.mkdir(parents=True, exist_ok=True)
    networks = {name: network.load(net_dir / name) for name in ("mtp_spx", "mtp_vix", "ptm")}
    lines = [f"scale {args.scale}: {test['n_draws']} test draws, {spec['n_paths']} Monte-Carlo paths per draw; missing implied vols: SPX {test['share_nan_spx']:.2%}, VIX {test['share_nan_vix']:.2%} of grid points"]

    u_test = network.scale_inputs(test["theta"], bounds)
    predicted = {market: np.asarray(predict_surface(networks[f"mtp_{market}"], u_test)) for market in ("spx", "vix")}
    absolute = {market: np.abs(predicted[market] - test[f"iv_{market}"]) for market in ("spx", "vix")}
    relative = {market: absolute[market] / test[f"iv_{market}"] for market in ("spx", "vix")}
    heatmap_pair(np.nanmean(test["half_ci_spx"], 0), np.nanmean(test["half_ci_vix"], 0), spec, "Average Monte-Carlo half 95% interval of implied vols (Figure 3.2)", out_dir / "figure_3_2_mc_absolute.html")
    heatmap_pair(np.nanmean(absolute["spx"], 0), np.nanmean(absolute["vix"], 0), spec, "Average absolute error of MtP networks against Monte Carlo (Figure 3.3)", out_dir / "figure_3_3_nn_absolute.html")
    heatmap_pair(np.nanmean(test["half_ci_spx"] / test["iv_spx"], 0), np.nanmean(test["half_ci_vix"] / test["iv_vix"], 0), spec, "Average Monte-Carlo half 95% interval relative to implied vol (Figure C.1)", out_dir / "figure_C_1_mc_relative.html")
    heatmap_pair(np.nanmean(relative["spx"], 0), np.nanmean(relative["vix"], 0), spec, "Average relative error of MtP networks against Monte Carlo (Figure C.2)", out_dir / "figure_C_2_nn_relative.html")
    for market in ("spx", "vix"):
        finite = np.isfinite(absolute[market])
        inside = np.mean(absolute[market][finite] <= test[f"half_ci_{market}"][finite])
        lines.append(
            f"{market.upper()} pricing: mean absolute network error {absolute[market][finite].mean():.4f}, mean Monte-Carlo half interval "
            f"{test[f'half_ci_{market}'][finite].mean():.4f}, share of grid points where the network is inside the Monte-Carlo interval {inside:.1%}"
        )

    test = _dataset.load(args.scale, "test", complete_only=True)
    lines.append(f"calibration on {len(test['theta'])} complete test draws ({test['n_dropped']} dropped)")

    calibrate = mtp_calibrator(networks["mtp_spx"], networks["mtp_vix"], bounds)
    mtp = [calibrate(test["iv_spx"][j], test["iv_vix"][j]) for j in range(len(test["theta"]))]
    theta_mtp = np.array([result["theta"] for result in mtp])
    theta_ptm = ptm_calibrate(networks["ptm"], test["iv_spx"], test["iv_vix"], bounds)
    width = bounds[:, 1] - bounds[:, 0]
    nae = {"PtM": np.abs(theta_ptm - test["theta"]) / width, "MtP": np.abs(theta_mtp - test["theta"]) / width}
    rmse = {}
    for method, theta in (("PtM", theta_ptm), ("MtP", theta_mtp)):
        u = network.scale_inputs(theta, bounds)
        rmse[method] = {market: np.sqrt(np.mean((np.asarray(predict_surface(networks[f"mtp_{market}"], u)) - test[f"iv_{market}"]) ** 2, axis=1)) for market in ("spx", "vix")}
    converged = np.array([result["converged"] for result in mtp])
    gradient_norm = np.array([result["projected_gradient_norm"] for result in mtp])
    lines.append(f"MtP calibration: {converged.mean():.1%} converged by the L-BFGS-B criterion, median projected gradient norm {np.median(gradient_norm):.2e}, max {gradient_norm.max():.2e}")
    names = _dataset.theta_names(spec)
    for method in ("PtM", "MtP"):
        lines.append(f"{method} median NAE: " + ", ".join(f"{name} {value:.3f}" for name, value in zip(names, np.median(nae[method], axis=0))))
        lines.append(f"{method} median RMSE: SPX {np.median(rmse[method]['spx']):.4f}, VIX {np.median(rmse[method]['vix']):.4f}")

    figure = make_subplots(rows=5, cols=3, subplot_titles=names)
    quantiles = np.linspace(0, 1, len(test["theta"]))
    for p in range(len(names)):
        for method, color in (("PtM", "#1f77b4"), ("MtP", "#ff7f0e")):
            figure.add_trace(go.Scatter(x=quantiles, y=np.sort(nae[method][:, p]), name=method, line={"color": color}, showlegend=p == 0), row=p // 3 + 1, col=p % 3 + 1)
    figure.update_layout(title="Empirical quantiles of NAE of calibrated parameters (Figure C.3)", height=1200)
    figure.write_html(out_dir / "figure_C_3_nae.html")

    figure = make_subplots(rows=1, cols=2, subplot_titles=("SPX RMSE", "VIX RMSE"))
    for column, market in enumerate(("spx", "vix"), start=1):
        for method, color in (("PtM", "#1f77b4"), ("MtP", "#ff7f0e")):
            figure.add_trace(go.Histogram(x=rmse[method][market], name=method, marker_color=color, opacity=0.7, showlegend=column == 1), row=1, col=column)
    figure.update_layout(barmode="overlay", title="Reconstruction RMSE of the surfaces at the calibrated parameters (Figure 3.4)")
    figure.write_html(out_dir / "figure_3_4_rmse.html")

    (out_dir / "evaluate_report.txt").write_text("\n".join(lines) + "\n")
    (out_dir / "calibrated_test_parameters.json").write_text(json.dumps({"names": names, "true": test["theta"].tolist(), "PtM": theta_ptm.tolist(), "MtP": theta_mtp.tolist()}))


if __name__ == "__main__":
    main()
