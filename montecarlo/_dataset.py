"""Reads the synthetic dataset written by montecarlo/generate.py; numpy only, shared by the JAX scripts."""
import hashlib
import json
import pathlib

import numpy as np

DATA_DIR = pathlib.Path("data/synthetic")
MAX_RELATIVE_HALF_INTERVAL = 0.2


def load_spec(scale):
    return json.loads((DATA_DIR / scale / "spec.json").read_text())


def theta_names(spec):
    """lambda, eta, a, b, c, z0_1, ..., z0_n: the columns of theta and of the calibrated-parameter files."""
    return list(spec["omega_names"]) + [f"z0_{i}" for i in range(1, spec["n"] + 1)]


def bounds(spec):
    """Box of theta = (omega, z0), one row per coordinate."""
    return np.vstack([np.array(spec["omega_bounds"]), np.tile(spec["z0_bounds"], (spec["n"], 1))])


def load(scale, split, complete_only=False):
    """theta, flattened surfaces (maturity-major) and Monte-Carlo half intervals.

    An implied vol is missing (nan) when it could not be inverted or when its Monte-Carlo half 95% interval
    exceeds MAX_RELATIVE_HALF_INTERVAL times the implied vol; the second case removes the unreliable
    estimates of exploding draws, where SPX implied vols reach the solver bracket of 20.
    With complete_only, draws with any missing implied vol are dropped, which the PtM network needs
    (its input is the whole surface pair).
    """
    arrays = np.load(DATA_DIR / scale / f"{split}.npz")
    n = arrays["omega"].shape[0]
    iv, half_ci = {}, {}
    for market in ("spx", "vix"):
        half_ci[market] = arrays[f"half_ci_{market}"].reshape(n, -1)
        iv[market] = arrays[f"iv_{market}"].reshape(n, -1)
        iv[market] = np.where(half_ci[market] <= MAX_RELATIVE_HALF_INTERVAL * iv[market], iv[market], np.nan)
    keep = np.isfinite(iv["spx"]).all(axis=1) & np.isfinite(iv["vix"]).all(axis=1) if complete_only else np.ones(n, bool)
    return {
        "theta": np.hstack([arrays["omega"], arrays["z0"]])[keep],
        "iv_spx": iv["spx"][keep],
        "iv_vix": iv["vix"][keep],
        "half_ci_spx": half_ci["spx"][keep],
        "half_ci_vix": half_ci["vix"][keep],
        "n_draws": n,
        "n_dropped": int(np.sum(~keep)),
        "share_nan_spx": float(np.mean(~np.isfinite(iv["spx"]))),
        "share_nan_vix": float(np.mean(~np.isfinite(iv["vix"]))),
    }


def fingerprint(paths):
    """Short sha256 of the files' bytes, stored with a cached fit to tell whether it saw the same data."""
    digest = hashlib.sha256()
    for path in paths:
        digest.update(pathlib.Path(path).read_bytes())
    return digest.hexdigest()[:16]
