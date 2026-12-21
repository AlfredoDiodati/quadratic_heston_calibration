# montecarlo/hedging_data.py

Paths and NN_DML training data for the synthetic hedging experiment, written to `data/synthetic/hedging/`.
Setting of the paper (omega = (1, 1.2, 0.35, 0.2, 0.0025), S_0 = 100, Z_0 = 0, K = 98, T = 0.08), step
0.00125 instead of 0.0012 so that the NN_DML output maturities 0.02..0.1 lie on the grid. The box of initial
states for NN_DML (not specified in the paper) is the 0.1% to 99.9% quantile range of S and of each factor
along the hedging paths.
