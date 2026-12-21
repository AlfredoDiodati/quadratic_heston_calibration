# montecarlo/hedging.py

Trains NN_DML (cached in `out/montecarlo/hedging/<scale>/nn_dml`), computes both hedging ratios on 5,000
simulated paths and the terminal P&L for rebalancing every 0.00125 and 0.00375. Output:
`hedging_report.txt`, `figure_4_1_pnl.html`.
