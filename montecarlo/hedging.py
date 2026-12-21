"""Hedging on synthetic data, Section 4.2 and Figure 4.1 (JAX side).

Reads the paths and NN_DML training data written by montecarlo/hedging_data.py and the NN_SPX^MtP network
trained at the given scale. Trains NN_DML (cached; --refit to train again), computes the hedging ratio of
both methods at every step of the 5,000 hedging paths, and evaluates the terminal P&L
J_T = J^delta_T - ((S_T - K)^+ - P_0), rebalancing every step (0.00125) or every 3 steps (0.00375).

Run from the project root: python -m montecarlo.hedging --scale toy
"""
import argparse
import json
import pathlib

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from model import network
from model.hedging import dml_delta, hedging_gains, mtp_delta
from montecarlo import _dataset


def train_dml(data_dir, out_path, maturities, box, refit):
    """Trains NN_DML on the files in data_dir, or loads the cached copy trained on the same files."""
    files = [data_dir / "dml_train.npz", data_dir / "dml_validation.npz"]
    metadata = {"data": _dataset.fingerprint(files), "options": network.DML_OPTIONS}

    def train():
        train, validation = (np.load(path) for path in files)
        output_mean = train["payoff"].mean(axis=0)
        output_std = train["payoff"].std()
        half_width = (box[:, 1] - box[:, 0]) / 2

        def scaled(arrays):
            return (
                network.scale_inputs(arrays["X0"], box),
                (arrays["payoff"] - output_mean) / output_std,
                arrays["dpayoff"] * half_width / output_std,
            )

        result = network.fit_differential(*scaled(train), *scaled(validation))
        return result, {"input_box": box, "output_mean": output_mean, "output_std": np.full(len(maturities), output_std), "maturities": maturities}

    return network.load_or_fit(out_path, metadata, train, refit)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", default="toy")
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    data_dir = pathlib.Path("data/synthetic/hedging")
    out_dir = pathlib.Path("out/montecarlo/hedging") / args.scale
    out_dir.mkdir(parents=True, exist_ok=True)
    setting = json.loads((data_dir / "setting.json").read_text())
    paths = np.load(data_dir / "paths.npz")
    spec = _dataset.load_spec(args.scale)
    bounds = _dataset.bounds(spec)
    omega = np.array(setting["omega"])
    K, T, P_0 = setting["K"], setting["T"], setting["P_0"]

    network_spx = network.load(pathlib.Path("out/montecarlo/networks") / args.scale / "mtp_spx")
    network_dml = train_dml(data_dir, out_dir / "nn_dml", np.array(setting["dml_maturities"]), np.array(setting["state_box"]), args.refit)

    S, Z_i, times = paths["S"], paths["Z_i"], paths["times"]
    n_paths, n_times = S.shape
    S_now = S[:, :-1].ravel()
    Z_now = Z_i[:, :-1, :].reshape(-1, Z_i.shape[-1])
    tau = np.tile(T - times[:-1], n_paths)
    delta = {
        "NN_SPX^MtP": np.asarray(mtp_delta(network_spx, bounds, omega, np.array(spec["k_SPX"]), np.array(spec["maturities"]))(S_now, Z_now, K, tau)).reshape(n_paths, -1),
        "NN_DML": np.asarray(dml_delta(network_dml, omega[1])(S_now, Z_now, tau)).reshape(n_paths, -1),
    }
    payoff_change = np.maximum(S[:, -1] - K, 0.0) - P_0

    outside_box = np.mean(np.abs(Z_now) > 0.5)
    lines = [
        f"omega {omega}, S_0 {setting['S_0']}, K {K}, T {T}, step {setting['dt']}, {n_paths} hedging paths",
        f"P_0 by Monte Carlo over {setting['n_pricing_paths']} paths: {P_0:.4f} +- {setting['P_0_half_ci']:.4f} (paper: 2.9)",
        f"share of factor values Z^i_t along the paths outside [-0.5, 0.5], where NN_SPX^MtP was trained: {outside_box:.1%}",
        f"NN_DML: {network_dml['n_epochs']} epochs, final validation loss {network_dml['history']['validation_loss'][-1]:.4g}",
        f"no hedge at all: J_T standard deviation {payoff_change.std():.3f}",
    ]
    figure = make_subplots(rows=1, cols=2, subplot_titles=[f"rebalancing every {m * setting['dt']:.5f}" for m in (1, 3)])
    for column, rebalance_every in enumerate((1, 3), start=1):
        for method, color in (("NN_DML", "#1f77b4"), ("NN_SPX^MtP", "#ff7f0e")):
            J_T = hedging_gains(S, delta[method], rebalance_every)[:, -1] - payoff_change
            lines.append(
                f"{method}, rebalancing every {rebalance_every * setting['dt']:.5f}: J_T mean {J_T.mean():+.3f}, standard deviation {J_T.std():.3f}, "
                f"1% and 99% quantiles {np.quantile(J_T, 0.01):+.3f} {np.quantile(J_T, 0.99):+.3f}"
            )
            figure.add_trace(go.Histogram(x=J_T, xbins={"start": -2, "end": 2, "size": 0.05}, histnorm="probability density", name=method,
                                          marker_color=color, opacity=0.7, showlegend=column == 1), row=1, col=column)
    figure.update_layout(barmode="overlay", title=f"Hedging P&L J_T on simulated paths, P_0 = {P_0:.2f} (Figure 4.1)")
    figure.write_html(out_dir / "figure_4_1_pnl.html")
    (out_dir / "hedging_report.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
