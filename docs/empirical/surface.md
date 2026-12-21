# empirical/surface.py

For each date and market, the expiries that bracket each grid maturity (at most 8 slices) are fitted by raw
SVI and written to `data/cleaned/{spx,vix}_svi_slices.parquet` with fit RMSE and the share of fitted vols
inside the bid-ask interval. The grid surfaces on the paper's k and T are written to
`data/cleaned/ivs_grid.parquet` (long format: date, market, T, k, iv), only for dates with both markets.
