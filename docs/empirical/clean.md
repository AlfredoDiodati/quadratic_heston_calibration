# empirical/clean.py

From `data/raw/*.7z` (OptionsDX end-of-day files, 2020) to `data/cleaned/{spx,vix}_options.parquet`, one row
per out-of-the-money quote: date, expiry, T (calendar days / 365), spot, parity forward F, discount factor D,
strike K, k = log(K / F), is_call, bid, ask, iv_bid, iv_ask, iv_mid. Filters are listed in the module
docstring. The vendor's own implied vols are not used: for VIX options they are computed against the VIX
spot, while the options are written on the VIX future.
