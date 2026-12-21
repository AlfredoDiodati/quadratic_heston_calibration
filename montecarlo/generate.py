"""Synthetic dataset of Section 3.1: draws (omega, z0) and computes Monte-Carlo IVS_SPX and IVS_VIX.

omega ~ U[0.5, 2.5] x U[1.0, 1.5] x U[0.1, 0.6] x U[0.01, 0.5] x U[0.000001, 0.03] (paper: c from 0.0001).
z0: a quarter of the draws from U[-0.5, 0.5]^10 as in the paper, three quarters from independent N(0, 0.08^2) coordinates
truncated to the same box (redrawn until inside). The paper's market calibrations have every |z0_i| below 0.2,
a region the uniform box almost never visits, and z0 near 0 gives the low, upward-sloping SPX term
structures of calm markets; footnote 6 of the paper suggests Gaussian sampling for this reason.
Scale "full" is the paper: 150,000 / 20,000 / 10,000 draws, 50,000 paths each.
Scale "toy" is reduced: 8,000 / 1,000 / 500 draws, 10,000 paths each.
Scale "medium" checks how errors fall with the number of draws: 40,000 / 5,000 / 2,500 draws, 10,000 paths each.
Draws are written in chunks of 500 so an interrupted run resumes where it stopped.

Run from the project root: python -m montecarlo.generate --scale toy
"""
import argparse
import json
import pathlib
import time

import numpy as np

from model.quadratic_heston import OMEGA_BOUNDS, OMEGA_NAMES, PAPER_SPEC, Z0_BOUNDS, implied_vol_surfaces, kernel

SCALES = {
    "toy": {"n_draws": {"train": 8_000, "validation": 1_000, "test": 500}, "n_paths": 10_000},
    "medium": {"n_draws": {"train": 40_000, "validation": 5_000, "test": 2_500}, "n_paths": 10_000},
    "full": {"n_draws": {"train": 150_000, "validation": 20_000, "test": 10_000}, "n_paths": 50_000},
}
SPLIT_SEEDS = {"train": 0, "validation": 1, "test": 2}
CHUNK = 500
Z0_CONCENTRATED_SHARE = 0.75
Z0_CONCENTRATED_SD = 0.08


def sample_parameters(n_draws, seed):
    rng = np.random.default_rng(seed)
    omega = rng.uniform(OMEGA_BOUNDS[:, 0], OMEGA_BOUNDS[:, 1], size=(n_draws, len(OMEGA_NAMES)))
    z0 = rng.uniform(Z0_BOUNDS[0], Z0_BOUNDS[1], size=(n_draws, PAPER_SPEC["n"]))
    concentrated = rng.random(n_draws) < Z0_CONCENTRATED_SHARE
    gaussian = rng.normal(0.0, Z0_CONCENTRATED_SD, size=(n_draws, PAPER_SPEC["n"]))
    outside = (gaussian < Z0_BOUNDS[0]) | (gaussian > Z0_BOUNDS[1])
    while outside.any():
        gaussian[outside] = rng.normal(0.0, Z0_CONCENTRATED_SD, size=outside.sum())
        outside = (gaussian < Z0_BOUNDS[0]) | (gaussian > Z0_BOUNDS[1])
    z0[concentrated] = gaussian[concentrated]
    return omega, z0


def generate_chunk(omega, z0, n_paths, first_seed):
    keys = ("iv_spx", "iv_vix", "half_ci_spx", "half_ci_vix", "vix_future")
    out = {key: [] for key in keys}
    for j in range(omega.shape[0]):
        surfaces = implied_vol_surfaces(omega[j], z0[j], PAPER_SPEC, n_paths, seed=first_seed + j)
        for key in keys:
            out[key].append(surfaces[key])
    return {"omega": omega, "z0": z0} | {key: np.stack(value) for key, value in out.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=SCALES, default="toy")
    scale = parser.parse_args().scale
    config = SCALES[scale]
    data_dir = pathlib.Path("data/synthetic") / scale
    chunk_dir = data_dir / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    log_path = pathlib.Path("out/montecarlo") / f"generate_{scale}_log.txt"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    spec = {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in PAPER_SPEC.items()}
    c_i, gamma_i = kernel(PAPER_SPEC["alpha"], PAPER_SPEC["n"], PAPER_SPEC["x_star"])
    metadata = spec | {
        "c_i": c_i.tolist(), "gamma_i": gamma_i.tolist(),
        "omega_names": OMEGA_NAMES, "omega_bounds": OMEGA_BOUNDS.tolist(), "z0_bounds": Z0_BOUNDS.tolist(),
        "n_paths": config["n_paths"], "n_draws": config["n_draws"], "split_seeds": SPLIT_SEEDS,
        "z0_sampling": {"concentrated_share": Z0_CONCENTRATED_SHARE, "concentrated_sd": Z0_CONCENTRATED_SD},
    }
    (data_dir / "spec.json").write_text(json.dumps(metadata, indent=1))

    with open(log_path, "a") as log:
        for split, n_draws in config["n_draws"].items():
            omega, z0 = sample_parameters(n_draws, SPLIT_SEEDS[split])
            for start in range(0, n_draws, CHUNK):
                chunk_path = chunk_dir / f"{split}_{start:07d}.npz"
                if chunk_path.exists():
                    continue
                tic = time.perf_counter()
                stop = min(start + CHUNK, n_draws)
                first_seed = SPLIT_SEEDS[split] * 10_000_000 + start
                np.savez(chunk_path, **generate_chunk(omega[start:stop], z0[start:stop], config["n_paths"], first_seed))
                log.write(f"{split} draws {start}-{stop} done in {time.perf_counter() - tic:.1f} s\n")
                log.flush()
            chunks = [np.load(path) for path in sorted(chunk_dir.glob(f"{split}_*.npz"))]
            merged = {key: np.concatenate([chunk[key] for chunk in chunks]) for key in chunks[0].files}
            finite = np.isfinite(merged["iv_spx"]).all(axis=(1, 2)) & np.isfinite(merged["iv_vix"]).all(axis=(1, 2))
            np.savez(data_dir / f"{split}.npz", **merged)
            log.write(f"{split}: {n_draws} draws, {np.sum(~finite)} with at least one implied vol that could not be inverted\n")
            log.flush()


if __name__ == "__main__":
    main()
