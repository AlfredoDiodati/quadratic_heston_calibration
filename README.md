# Calibration of Quadratic Rough Heston model

This repo calibrates the Quadratic Rough Heston (QRH) model on simulated and real option data. The methodology is the same as the paper:

"Deep calibration of the quadratic rough Heston model", (2022) by Mathieu Rosenbaum and Jianfei Zhang

with the only major difference being the SPX and VIX option quotes, which are taken from OptionsDX.com, and only the end of day quotes are considered.

All the computations are made in CPU-JIT compilation. The simulation study is made in numba, while the neural networks computations are made in JAX. This choice is made because on the specific machine on which the computations were made, numba is generally faster on CPU but JAX has automatic differentiation for neural network training. Different machines with performant GPUs may benefit from using a JAX-only pipeline.

The scripts can be run as "toy versions", which require less computations, an "intermediate" version, and a "realistic" version, which follows the paper's original procedure.

At the intermediate version, the results of the simulation study of the paper are replicated even with a third of the simulations, while the empirical results differ substantially for some of the dates. We speculate these differences are due to a combination of different datasets and fewer simulations. For example, one of the motivating advantages of QRH is to capture the strong Zumbach effect (see the paper above for more details), which is stronger if observed at intraday frequencies, while instead our dataset only includes end of day quotes.

## Selected results

The plots below come from the intermediate version (40,000 training draws with 10,000 paths each, against 150,000 draws with 50,000 paths in the paper).

### Pricing error of the networks

![Mean absolute error of the MtP networks](plots/MC_MAE_mtp_networks.png)

Average absolute difference between the implied vols of the model-to-price networks and the Monte-Carlo implied vols, over 2,500 test draws. The error is largest at the shortest maturity. On average it is smaller than the Monte-Carlo half 95% confidence interval, for both SPX (0.0065 against 0.011) and VIX (0.045 against 0.061).

### Hedging on simulated paths

![Distribution of the hedging error on simulated paths](plots/MC_hedging.png)

A call with strike 98 and maturity 0.08 (S_0 = 100) is hedged on 5,000 simulated paths, with the same parameters as the paper. The hedging ratio comes either from the SPX model-to-price network (NN_SPX^MtP) or from a network trained with differential machine learning (NN_DML). With the finer rebalancing, the standard deviation of the final hedging error is 0.28 for NN_SPX^MtP and 0.82 for NN_DML, against 2.23 without hedging.

### Daily calibration in 2020

![Reconstruction RMSE of the SPX and VIX surfaces in 2020](plots/EMP_RMSE_VIX_n_SPX.png)

Each day of 2020 is calibrated separately on the SPX and VIX surfaces together. The plot shows the RMSE between the calibrated and the market surfaces. The median RMSE is 0.0061 for SPX and 0.0186 for VIX, close to the paper (about 0.007 and 0.02). The fit gets worse in March and October 2020.

### Model against market quotes

![VIX bid and ask against the calibrated model, 15 January 2020](plots/EMP_VIX_bid_ask_vs_model.png)

VIX smiles simulated with 50,000 paths at the parameters calibrated on 15 January 2020, against the market bid and ask. The model is inside the bid-ask spread for the first three expiries and above the ask for the last one.

### Hedging SPX calls in 2020

![Hedging P&L of two SPX calls in 2020](plots/EMP_hedging_P%26L_SPX_calls.png)

Two one-month SPX calls are hedged daily: one expiring on 21 February 2020 and one on 20 March 2020, which goes through the COVID crash. The parameters are calibrated on the first day only. The dashed line is the change in the option price, the solid lines are the gains of the hedging portfolios, all divided by the initial option price. On both calls the two networks end closer to the option price than Black-Scholes, as in the paper.
