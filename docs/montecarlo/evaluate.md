# montecarlo/evaluate.py

On the test split: Figures 3.2 and C.1 (Monte-Carlo half 95% interval, absolute and relative to the implied
vol), 3.3 and C.2 (network error against Monte Carlo), 3.4 (RMSE of the surfaces rebuilt by the MtP networks
at the PtM and MtP estimates), C.3 (quantiles of NAE per parameter). Report: `evaluate_report.txt`.

Pricing errors use every test draw, ignoring missing implied vols; calibration uses complete test draws only,
so PtM and MtP are compared on the same draws.

See "Discrepancies with the paper" in docs/README.md.
