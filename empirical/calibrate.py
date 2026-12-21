"""Daily MtP calibration of the quadratic rough Heston model to the 2020 SPX and VIX grids (Section 3.3).

Each quote date is calibrated on its own by (3.1), L-BFGS-B started from the centre of the sampling box,
with the MtP networks trained at the given scale. Writes the calibrated parameters, the reconstruction
RMSE of both surfaces and the convergence status per date, then the analogues of Figures 3.7, 3.8 and C.6.
Results are cached and reused when the networks are unchanged; pass --refit to calibrate again.

Run from the project root: python -m empirical.calibrate --scale toy
"""
import argparse
import json
import pathlib

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from model import network
from model.calibration import mtp_calibrator
from montecarlo import _dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", default="toy")
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    spec = _dataset.load_spec(args.scale)
    bounds = _dataset.bounds(spec)
    net_dir = pathlib.Path("out/montecarlo/networks") / args.scale
    out_dir = pathlib.Path("out/empirical") / args.scale
    out_dir.mkdir(parents=True, exist_ok=True)
    networks = {name: network.load(net_dir / name) for name in ("mtp_spx", "mtp_vix")}
    names = _dataset.theta_names(spec)

    surface = pd.read_parquet("data/cleaned/ivs_grid.parquet").sort_values(["date", "market", "T", "k"])
    fingerprint = {"networks": [networks[name]["metadata"] for name in networks], "surface_rows": len(surface)}
    cache = out_dir / "calibrated_parameters.csv"
    cache_metadata = out_dir / "calibrated_parameters.json"
    if not args.refit and cache.exists() and json.loads(cache_metadata.read_text()) == fingerprint:
        results = pd.read_csv(cache, parse_dates=["date"])
    else:
        calibrate = mtp_calibrator(networks["mtp_spx"], networks["mtp_vix"], bounds)
        rows = []
        for date, day in surface.groupby("date"):
            iv_spx = day.loc[day["market"] == "spx", "iv"].to_numpy()
            iv_vix = day.loc[day["market"] == "vix", "iv"].to_numpy()
            result = calibrate(iv_spx, iv_vix)
            rows.append({"date": date} | dict(zip(names, result["theta"])) | {
                key: result[key] for key in ("rmse_spx", "rmse_vix", "objective", "converged", "projected_gradient_norm", "n_iterations")
            })
        results = pd.DataFrame(rows)
        results.to_csv(cache, index=False)
        cache_metadata.write_text(json.dumps(fingerprint))

    c_i = np.array(spec["c_i"])
    results["Z0"] = results[names[len(spec["omega_names"]):]].to_numpy() @ c_i
    at_bound = np.isclose(results[names].to_numpy(), bounds[:, 0]) | np.isclose(results[names].to_numpy(), bounds[:, 1])
    lines = [
        f"scale {args.scale}: {len(results)} dates calibrated",
        f"converged by the L-BFGS-B criterion: {results['converged'].mean():.1%}, median projected gradient norm {results['projected_gradient_norm'].median():.2e}",
        f"median RMSE: SPX {results['rmse_spx'].median():.4f}, VIX {results['rmse_vix'].median():.4f} (implied-vol units, network surface against the market grid)",
        "share of dates with the parameter at a bound of the sampling box: " + ", ".join(f"{name} {share:.0%}" for name, share in zip(names, at_bound.mean(axis=0))),
    ]
    (out_dir / "calibrate_report.txt").write_text("\n".join(lines) + "\n")

    shown = list(spec["omega_names"]) + ["Z0"]
    figure = make_subplots(rows=len(shown), cols=1, subplot_titles=shown, shared_xaxes=True)
    for row, name in enumerate(shown, start=1):
        figure.add_trace(go.Scatter(x=results["date"], y=results[name], line={"color": "#9ecae1"}, name="daily", showlegend=row == 1), row=row, col=1)
        figure.add_trace(go.Scatter(x=results["date"], y=results[name].rolling(10).mean(), line={"color": "#ff7f0e"}, name="10-day moving average", showlegend=row == 1), row=row, col=1)
    figure.update_layout(title="Calibrated parameters, 2020 (Figure C.6)", height=1400)
    figure.write_html(out_dir / "figure_C_6_parameters.html")

    figure = make_subplots(rows=2, cols=1, subplot_titles=("IVS_SPX reconstruction RMSE (Figure 3.7)", "IVS_VIX reconstruction RMSE (Figure 3.8)"), shared_xaxes=True)
    for row, market in enumerate(("spx", "vix"), start=1):
        figure.add_trace(go.Scatter(x=results["date"], y=results[f"rmse_{market}"], name=market.upper()), row=row, col=1)
    figure.update_layout(title="Historical reconstruction RMSE, 2020")
    figure.write_html(out_dir / "figure_3_7_3_8_rmse.html")


if __name__ == "__main__":
    main()
