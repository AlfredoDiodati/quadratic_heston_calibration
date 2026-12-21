"""Cleans the 2020 end-of-day SPX and VIX option quotes into implied vols against parity-implied forwards.

For each quote date and expiry, put-call parity C - P = D (F - K) holds strike by strike, so a least-squares
line of mid(C) - mid(P) on K over strikes quoted on both sides gives the discount factor D = -slope and the
forward F = intercept / D. For SPX only strikes within 5% of the spot enter the regression; for VIX all
strikes do, and F is the VIX future of that expiry, which is what VIX options are written on.
Each strike keeps its out-of-the-money option (put below F, call at or above F). Bid, ask and mid Black
implied vols use undiscounted prices price / D against F. Maturity T = calendar days / 365.

Kept: 3 <= calendar days to expiry <= 120, bid > 0, ask > bid, at least 3 strikes in the parity regression,
0.9 < D <= 1.01, log-moneyness k = log(K / F) in [-0.4, 0.15] for SPX and [-0.4, 0.8] for VIX.

Run from the project root: python -m empirical.clean
"""
import pathlib

import numpy as np
import pandas as pd
import py7zr

from model._black import implied_vol

RAW = {"spx": "data/raw/spx_eod_2020-wh6jt7.7z", "vix": "data/raw/vix_eod_2020-km0rof.7z"}
EXTRACTED = pathlib.Path("data/raw/extracted")
CLEANED = pathlib.Path("data/cleaned")
COLUMNS = ["QUOTE_DATE", "UNDERLYING_LAST", "EXPIRE_DATE", "STRIKE", "C_BID", "C_ASK", "P_BID", "P_ASK"]
K_RANGE = {"spx": (-0.4, 0.15), "vix": (-0.4, 0.8)}
PARITY_WINDOW = {"spx": 0.05, "vix": np.inf}


def read_month(path, min_days=3, max_days=120):
    frame = pd.read_csv(path, skipinitialspace=True, low_memory=False)
    frame.columns = [column.strip().strip("[]") for column in frame.columns]
    frame = frame[COLUMNS].copy()
    for column in COLUMNS[3:] + ["UNDERLYING_LAST"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["date"] = pd.to_datetime(frame["QUOTE_DATE"].str.strip())
    frame["expiry"] = pd.to_datetime(frame["EXPIRE_DATE"].str.strip())
    frame["days"] = (frame["expiry"] - frame["date"]).dt.days
    return frame[(frame["days"] >= min_days) & (frame["days"] <= max_days)]


def parity(group, window):
    both = group[(group["C_BID"] > 0) & (group["P_BID"] > 0) & (group["C_ASK"] > group["C_BID"]) & (group["P_ASK"] > group["P_BID"])]
    both = both[np.abs(both["STRIKE"] / both["UNDERLYING_LAST"] - 1) <= window]
    if len(both) < 3:
        return pd.Series({"F": np.nan, "D": np.nan})
    difference = 0.5 * (both["C_BID"] + both["C_ASK"]) - 0.5 * (both["P_BID"] + both["P_ASK"])
    slope, intercept = np.polyfit(both["STRIKE"], difference, 1)
    return pd.Series({"F": intercept / -slope, "D": -slope})


def clean_market(market):
    frames = []
    for path in sorted((EXTRACTED / market).glob("*.txt")):
        quotes = read_month(path)
        forwards = quotes.groupby(["date", "expiry"]).apply(parity, window=PARITY_WINDOW[market], include_groups=False).reset_index()
        quotes = quotes.merge(forwards, on=["date", "expiry"])
        quotes = quotes[(quotes["D"] > 0.9) & (quotes["D"] <= 1.01) & np.isfinite(quotes["F"])]
        is_call = quotes["STRIKE"] >= quotes["F"]
        out = pd.DataFrame({
            "date": quotes["date"], "expiry": quotes["expiry"], "T": quotes["days"] / 365,
            "spot": quotes["UNDERLYING_LAST"], "F": quotes["F"], "D": quotes["D"], "K": quotes["STRIKE"],
            "k": np.log(quotes["STRIKE"] / quotes["F"]), "is_call": is_call,
            "bid": np.where(is_call, quotes["C_BID"], quotes["P_BID"]),
            "ask": np.where(is_call, quotes["C_ASK"], quotes["P_ASK"]),
        })
        low, high = K_RANGE[market]
        out = out[(out["bid"] > 0) & (out["ask"] > out["bid"]) & (out["k"] >= low) & (out["k"] <= high)]
        for side in ("bid", "ask"):
            out[f"iv_{side}"] = implied_vol(out[side] / out["D"], out["F"], out["K"], out["T"], out["is_call"])
        out["iv_mid"] = implied_vol(0.5 * (out["bid"] + out["ask"]) / out["D"], out["F"], out["K"], out["T"], out["is_call"])
        frames.append(out[np.isfinite(out["iv_mid"])])
    return pd.concat(frames, ignore_index=True)


def main():
    CLEANED.mkdir(parents=True, exist_ok=True)
    lines = []
    for market, archive_path in RAW.items():
        target = EXTRACTED / market
        if not any(target.glob("*.txt")):
            with py7zr.SevenZipFile(archive_path) as archive:
                archive.extractall(path=target)
        cleaned = clean_market(market)
        cleaned.to_parquet(CLEANED / f"{market}_options.parquet")
        lines.append(
            f"{market.upper()}: {len(cleaned)} out-of-the-money quotes, {cleaned['date'].nunique()} quote dates, "
            f"{cleaned.groupby('date')['expiry'].nunique().median():.0f} expiries per date (median), "
            f"bid implied vol missing for {cleaned['iv_bid'].isna().mean():.1%} of quotes"
        )
    pathlib.Path("out/empirical").mkdir(parents=True, exist_ok=True)
    pathlib.Path("out/empirical/clean_report.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
