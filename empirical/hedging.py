"""Daily hedging of two 2020 SPX calls with market data, the analogue of Figure 4.2 (JAX side).

Reads the data written by empirical/hedging_data.py. Hedging ratios each quote date: NN_SPX^MtP at the first
day's omega and the filtered factors (method 1), NN_DML trained under the first day's omega (method 2), and
Black-Scholes at the first day's implied vol. Reports J^P_t = P_t - P_0 and J^delta_t, both divided by P_0,
and the terminal hedging error J_T = J^delta_T - J^P_T on the last quote date before expiry.

Run from the project root: python -m empirical.hedging --scale toy
"""
import argparse
import json
import pathlib

import jax.numpy as jnp
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from empirical.hedging_data import OPTIONS
from model import network
from model.hedging import black_scholes_delta, dml_delta, hedging_gains, mtp_delta
from montecarlo import _dataset
from montecarlo.hedging import train_dml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", default="toy")
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    spec = _dataset.load_spec(args.scale)
    bounds = _dataset.bounds(spec)
    network_spx = network.load(pathlib.Path("out/montecarlo/networks") / args.scale / "mtp_spx")
    out_dir = pathlib.Path("out/empirical") / args.scale / "hedging"
    out_dir.mkdir(parents=True, exist_ok=True)
    figure = make_subplots(rows=1, cols=len(OPTIONS), subplot_titles=[option["name"] for option in OPTIONS])
    lines = []

    for column, option in enumerate(OPTIONS, start=1):
        data_dir = pathlib.Path("data/cleaned/hedging") / args.scale / option["name"]
        setting = json.loads((data_dir / "setting.json").read_text())
        market = np.load(data_dir / "market.npz")
        omega, K = np.array(setting["omega"]), setting["K"]
        S, Z_i, P, tau, dates = market["S"], market["Z_i"], market["P"], market["tau"], market["dates"]
        box = np.array(setting["state_box"])
        network_dml = train_dml(data_dir, out_dir / f"nn_dml_{option['name']}", np.array(setting["dml_maturities"]), box, args.refit)

        delta = {
            "NN_SPX^MtP": np.asarray(mtp_delta(network_spx, bounds, omega, np.array(spec["k_SPX"]), np.array(spec["maturities"]))(S[:-1], Z_i[:-1], K, tau[:-1])),
            "NN_DML": np.asarray(dml_delta(network_dml, omega[1])(S[:-1], Z_i[:-1], tau[:-1])),
            "BS": np.asarray(black_scholes_delta(jnp.asarray(S[:-1]), K, jnp.asarray(tau[:-1]), setting["sigma_bs"])),
        }
        J_P = (P - P[0]) / P[0]
        states = np.column_stack([S, Z_i])
        outside_dml_box = np.mean((states < box[:, 0]) | (states > box[:, 1]), axis=0)
        lines.append(
            f"{option['name']}: hedged {dates[0]} to {dates[-1]} ({len(dates)} quote dates), S {S[0]:.0f} -> {S[-1]:.0f}, "
            f"P {P[0]:.2f} -> {P[-1]:.2f}, first-day omega {np.round(omega, 4).tolist()}, Black-Scholes vol {setting['sigma_bs']:.4f}"
        )
        lines.append(f"  share of quote dates with S outside the NN_DML training box: {outside_dml_box[0]:.0%}; with a factor outside it: {np.mean((states[:, 1:] < box[1:, 0]) | (states[:, 1:] > box[1:, 1])):.0%}")
        lines.append(f"  share of quote dates with a factor outside [-0.5, 0.5], where NN_SPX^MtP was trained: {np.mean(np.any(np.abs(Z_i) > 0.5, axis=1)):.0%}")
        figure.add_trace(go.Scatter(x=dates, y=J_P, name="J^P", line={"dash": "dash", "color": "#1f77b4"}, showlegend=column == 1), row=1, col=column)
        for method, color in (("NN_SPX^MtP", "#ff7f0e"), ("NN_DML", "#2ca02c"), ("BS", "#d62728")):
            J_delta = hedging_gains(S, delta[method], 1) / P[0]
            lines.append(f"  {method}: first delta {delta[method][0]:.3f}, J^delta_T {J_delta[-1]:+.3f}, J^P_T {J_P[-1]:+.3f}, J_T {J_delta[-1] - J_P[-1]:+.3f} (units of P_0)")
            figure.add_trace(go.Scatter(x=dates, y=J_delta, name=f"J^delta with {method}", line={"color": color}, showlegend=column == 1), row=1, col=column)
    figure.update_layout(title="Hedging P&L on two SPX calls, divided by P_0 (Figure 4.2 analogue, 2020)")
    figure.write_html(out_dir / "figure_4_2_pnl.html")
    (out_dir / "hedging_report.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
