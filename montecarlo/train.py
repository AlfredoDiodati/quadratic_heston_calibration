"""Trains the three networks of Section 3.1 on the synthetic dataset.

NN_SPX^MtP and NN_VIX^MtP: theta = (omega, z0) scaled to [-1, 1] -> 60 standardised implied vols each,
trained on every draw; missing implied vols are left out of the loss.
NN_(SPX,VIX)^PtM: the 120 standardised implied vols -> theta scaled to [-1, 1], trained on complete draws only.
Architecture and training follow Table 3.1 (model/network.py). A trained network is reused when its
cached copy was trained on the same data with the same options; pass --refit to train again.

Run from the project root: python -m montecarlo.train --scale toy
"""
import argparse
import pathlib

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from model import network
from montecarlo import _dataset


def train_one(name, x_train, y_train, x_validation, y_validation, scaler, metadata, out_dir, refit):
    return network.load_or_fit(out_dir / name, metadata, lambda: (network.fit(x_train, y_train, x_validation, y_validation), scaler), refit)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", default="toy")
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    spec = _dataset.load_spec(args.scale)
    bounds = _dataset.bounds(spec)
    out_dir = pathlib.Path("out/montecarlo/networks") / args.scale
    data_files = [_dataset.DATA_DIR / args.scale / f"{split}.npz" for split in ("train", "validation")]
    metadata = {"data": _dataset.fingerprint(data_files), "max_relative_half_interval": _dataset.MAX_RELATIVE_HALF_INTERVAL, "options": network.DEFAULT_OPTIONS}
    networks = {}
    lines = [f"scale {args.scale}"]

    train, validation = _dataset.load(args.scale, "train"), _dataset.load(args.scale, "validation")
    lines.append(
        f"MtP networks: {train['n_draws']} training and {validation['n_draws']} validation draws; missing implied vols: SPX {train['share_nan_spx']:.2%}, VIX {train['share_nan_vix']:.2%} of training grid points"
    )
    u_train, u_validation = network.scale_inputs(train["theta"], bounds), network.scale_inputs(validation["theta"], bounds)
    for market in ("spx", "vix"):
        mean, std = np.nanmean(train[f"iv_{market}"], axis=0), np.nanstd(train[f"iv_{market}"], axis=0)
        networks[f"mtp_{market}"] = train_one(
            f"mtp_{market}", u_train, (train[f"iv_{market}"] - mean) / std, u_validation, (validation[f"iv_{market}"] - mean) / std,
            {"output_mean": mean, "output_std": std}, metadata, out_dir, args.refit,
        )

    train, validation = _dataset.load(args.scale, "train", complete_only=True), _dataset.load(args.scale, "validation", complete_only=True)
    lines.append(f"PtM network: {len(train['theta'])} complete training draws ({train['n_dropped']} dropped), {len(validation['theta'])} complete validation draws ({validation['n_dropped']} dropped)")
    surfaces_train = np.hstack([train["iv_spx"], train["iv_vix"]])
    surfaces_validation = np.hstack([validation["iv_spx"], validation["iv_vix"]])
    mean, std = surfaces_train.mean(axis=0), surfaces_train.std(axis=0)
    networks["ptm"] = train_one(
        "ptm", (surfaces_train - mean) / std, network.scale_inputs(train["theta"], bounds),
        (surfaces_validation - mean) / std, network.scale_inputs(validation["theta"], bounds),
        {"input_mean": mean, "input_std": std}, metadata, out_dir, args.refit,
    )

    figure = make_subplots(rows=1, cols=3, subplot_titles=list(networks))
    for column, (name, trained) in enumerate(networks.items(), start=1):
        history = trained["history"]
        lines.append(
            f"{name}: {trained['n_epochs']} epochs, best epoch {trained['best_epoch']}, stopped early {trained['stopped_early']}, "
            f"best validation MSE (standardised units) {min(history['validation_loss']):.4g}"
        )
        for label in ("train_loss", "validation_loss"):
            figure.add_trace(go.Scatter(y=history[label], name=f"{name} {label}"), row=1, col=column)
    figure.update_yaxes(type="log")
    figure.update_layout(title=f"Training and validation MSE in standardised units, scale {args.scale}")
    figure.write_html(out_dir / "train_loss.html")
    (out_dir / "train_report.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
