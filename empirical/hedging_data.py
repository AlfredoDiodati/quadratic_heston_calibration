"""Market data for daily hedging of two 2020 SPX monthly calls, the analogue of Section 4.2 (numba side).

The paper hedges calls of 2017 and 2018, outside the 2020 data; the stand-ins are one-month calls slightly
out of the money at inception:
- maturity 21 February 2020, strike 3350, hedged from 21 January 2020 (before the COVID crash);
- maturity 20 March 2020, strike 3400, hedged from 20 February 2020 (through the crash).
On the first day, omega and z0 are the parameters calibrated by empirical/calibrate.py on that date. On each
later quote date the factors are updated with the SPX close through the implicit scheme
Z^i_{k+1} = (Z^i_k - lambda Z_k dt + eta (S_{k+1} - S_k) / S_k) / (1 + gamma_i dt), dt = calendar days / 365.
The option price P_t is the mid quote; the last date used is the last quote date before expiry.
The Black-Scholes benchmark uses the implied vol of the first day's mid price (zero rates, forward = spot).
NN_DML training data are simulated under the first day's omega from initial states drawn in the box of
states visited by 5,000 paths started from the first day's state (see montecarlo/hedging_data.py).

Run from the project root: python -m empirical.hedging_data --scale toy
"""
import argparse
import json
import pathlib

import numpy as np
import pandas as pd

from empirical.clean import EXTRACTED, read_month
from model._black import implied_vol
from model.quadratic_heston import OMEGA_NAMES, PAPER_SPEC, kernel, simulate
from montecarlo import _dataset
from montecarlo.hedging_data import DML_MATURITIES, DT, dml_samples, state_box

OPTIONS = [
    {"name": "call_2020-02-21_3350", "expiry": "2020-02-21", "K": 3350.0, "start": "2020-01-21"},
    {"name": "call_2020-03-20_3400", "expiry": "2020-03-20", "K": 3400.0, "start": "2020-02-20"},
]


def option_quotes(expiry, K, start):
    months = sorted({pd.Timestamp(start).month, pd.Timestamp(expiry).month})
    frames = [read_month(EXTRACTED / "spx" / f"spx_eod_2020{month:02d}.txt", min_days=1, max_days=60) for month in months]
    quotes = pd.concat(frames)
    quotes = quotes[(quotes["expiry"] == expiry) & (quotes["STRIKE"] == K) & (quotes["date"] >= start)].sort_values("date")
    return pd.DataFrame({
        "date": quotes["date"].to_numpy(), "S": quotes["UNDERLYING_LAST"].to_numpy(),
        "P": 0.5 * (quotes["C_BID"] + quotes["C_ASK"]).to_numpy(), "tau": quotes["days"].to_numpy() / 365,
    })


def factor_path(omega, z0, S, dates):
    lambda_, eta = omega[0], omega[1]
    c_i, gamma_i = kernel(PAPER_SPEC["alpha"], PAPER_SPEC["n"], PAPER_SPEC["x_star"])
    Z_i = np.empty((len(S), len(z0)))
    Z_i[0] = z0
    dt = np.diff(dates).astype("timedelta64[D]").astype(float) / 365
    for k in range(len(S) - 1):
        Z = c_i @ Z_i[k]
        Z_i[k + 1] = (Z_i[k] - lambda_ * Z * dt[k] + eta * (S[k + 1] - S[k]) / S[k]) / (1 + gamma_i * dt[k])
    return Z_i


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", default="toy")
    args = parser.parse_args()
    parameters = pd.read_csv(pathlib.Path("out/empirical") / args.scale / "calibrated_parameters.csv", parse_dates=["date"]).set_index("date")
    spec = PAPER_SPEC | {"dt": DT}
    for option in OPTIONS:
        out_dir = pathlib.Path("data/cleaned/hedging") / args.scale / option["name"]
        out_dir.mkdir(parents=True, exist_ok=True)
        quotes = option_quotes(option["expiry"], option["K"], option["start"])
        theta = parameters.loc[pd.Timestamp(option["start"]), _dataset.theta_names(_dataset.load_spec(args.scale))].to_numpy(float)
        omega, z0 = theta[:len(OMEGA_NAMES)], theta[len(OMEGA_NAMES):]
        S, dates = quotes["S"].to_numpy(), quotes["date"].to_numpy()
        Z_i = factor_path(omega, z0, S, dates)
        sigma_bs = float(implied_vol(quotes["P"].iloc[0], S[0], option["K"], quotes["tau"].iloc[0], True))
        np.savez(out_dir / "market.npz", dates=dates.astype("datetime64[D]").astype(str), S=S, Z_i=Z_i, P=quotes["P"].to_numpy(), tau=quotes["tau"].to_numpy())

        horizon = int(np.ceil(quotes["tau"].iloc[0] / DT))
        paths = simulate(omega, z0, spec, 5_000, seed=51, record_times=np.arange(1, horizon + 1) * DT)
        S_paths = np.hstack([np.ones((5_000, 1)), paths["S"]]) * S[0]
        Z_paths = np.concatenate([np.tile(z0, (5_000, 1, 1)), paths["Z_i"]], axis=1)
        box = state_box(S_paths, Z_paths)
        np.savez(out_dir / "dml_train.npz", **dml_samples(omega, box, option["K"], spec, 50_000, seed=61))
        np.savez(out_dir / "dml_validation.npz", **dml_samples(omega, box, option["K"], spec, 5_000, seed=71))
        (out_dir / "setting.json").write_text(json.dumps(option | {
            "omega": omega.tolist(), "z0": z0.tolist(), "sigma_bs": sigma_bs, "dml_maturities": DML_MATURITIES.tolist(),
            "state_box": box.tolist(), "dt": DT,
        }, indent=1))


if __name__ == "__main__":
    main()
