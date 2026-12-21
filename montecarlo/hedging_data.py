"""Simulated data for the synthetic hedging experiment of Section 4.2 (numba side).

Paper setting: omega = (1, 1.2, 0.35, 0.2, 0.0025), S_0 = 100, Z^i_0 = 0, call with K = 98 and T = 0.08.
The step is 0.00125 (paper: 0.0012) so that T and the output maturities 0.02, ..., 0.1 of NN_DML lie on the
grid; hedging every step or every 3 steps gives rebalancing intervals 0.00125 and 0.00375 (paper: 0.0012, 0.0036).
P_0 is the Monte-Carlo mean payoff of 50,000 paths; the first 5,000 of them, stored with S and the factors at
every step, are the hedging paths (the Brownian increments of the first rows do not depend on the path count).

Training data of NN_DML: initial states X0 = (S_0, Z^1_0, ..., Z^10_0) drawn uniformly in the box spanned by
the 0.1% and 99.9% quantiles of S and of each factor over all times of the hedging paths. From each X0 one
path gives payoffs (S_T - K)^+ at the five maturities and the label mean_j 1(S_Tj > K) dS_Tj / dX0.
50,000 training and 5,000 validation samples.

Run from the project root: python -m montecarlo.hedging_data
"""
import json
import pathlib

import numpy as np

from model.quadratic_heston import PAPER_SPEC, simulate, simulate_pathwise

OMEGA = np.array([1.0, 1.2, 0.35, 0.2, 0.0025])
S_0, K, T = 100.0, 98.0, 0.08
DT = 0.00125
DML_MATURITIES = np.array([0.02, 0.04, 0.06, 0.08, 0.1])
N_PRICING_PATHS, N_HEDGING_PATHS = 50_000, 5_000
N_DML_TRAIN, N_DML_VALIDATION = 50_000, 5_000


def dml_samples(omega, box, K, spec, n_samples, seed):
    rng = np.random.default_rng(seed)
    X0 = rng.uniform(box[:, 0], box[:, 1], size=(n_samples, box.shape[0]))
    result = simulate_pathwise(omega, X0, spec, seed + 1, DML_MATURITIES)
    in_the_money = result["S"] > K
    payoff = np.maximum(result["S"] - K, 0.0)
    dpayoff = (in_the_money[:, :, None] * result["dS_dX0"]).mean(axis=1)
    return {"X0": X0, "payoff": payoff, "dpayoff": dpayoff}


def state_box(S, Z_i):
    """Box of initial states for NN_DML: 0.1% and 99.9% quantiles of S and of each factor along the paths."""
    states = np.concatenate([S[..., None], Z_i], axis=-1).reshape(-1, Z_i.shape[-1] + 1)
    return np.quantile(states, [0.001, 0.999], axis=0).T


def main():
    out_dir = pathlib.Path("data/synthetic/hedging")
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = PAPER_SPEC | {"dt": DT}
    n_steps = int(round(T / DT))
    times = np.arange(1, n_steps + 1) * DT

    S_T = S_0 * simulate(OMEGA, np.zeros(10), spec, N_PRICING_PATHS, seed=21, record_times=[T])["S"][:, 0]
    P_0 = np.maximum(S_T - K, 0.0).mean()
    P_0_half_ci = 1.96 * np.maximum(S_T - K, 0.0).std() / np.sqrt(N_PRICING_PATHS)
    paths = simulate(OMEGA, np.zeros(10), spec, N_HEDGING_PATHS, seed=21, record_times=times)
    S = np.hstack([np.full((N_HEDGING_PATHS, 1), S_0), S_0 * paths["S"]])
    Z_i = np.concatenate([np.zeros((N_HEDGING_PATHS, 1, 10)), paths["Z_i"]], axis=1)
    np.savez(out_dir / "paths.npz", S=S, Z_i=Z_i, times=np.concatenate([[0.0], times]))

    box = state_box(S, Z_i)
    np.savez(out_dir / "dml_train.npz", **dml_samples(OMEGA, box, K, spec, N_DML_TRAIN, seed=31))
    np.savez(out_dir / "dml_validation.npz", **dml_samples(OMEGA, box, K, spec, N_DML_VALIDATION, seed=41))
    (out_dir / "setting.json").write_text(json.dumps({
        "omega": OMEGA.tolist(), "S_0": S_0, "K": K, "T": T, "dt": DT, "P_0": P_0, "P_0_half_ci": P_0_half_ci,
        "dml_maturities": DML_MATURITIES.tolist(), "state_box": box.tolist(),
        "n_pricing_paths": N_PRICING_PATHS, "n_hedging_paths": N_HEDGING_PATHS,
    }, indent=1))


if __name__ == "__main__":
    main()
