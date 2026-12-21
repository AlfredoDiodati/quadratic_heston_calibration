# model/hedging.py

Hedging ratio delta = dP/dS + (eta / S) sum_i dP/dZ^i, equation (4.2), for two approximations of the call
price P(S, Z):
- NN_SPX^MtP: Black-Scholes at the network implied vol at (omega, Z_t), interpolated linearly in k = log(K / S)
  (flat outside the strike grid) and in total variance across grid maturities (flat implied vol below 0.03
  and above 0.09);
- NN_DML: the network output interpolated linearly in time to maturity (flat outside 0.02 to 0.1).
Derivatives are exact autodiff derivatives of these approximations; the paper uses a finite difference in k.
`hedging_gains` computes J^delta of (4.3) on a path grid with a chosen rebalancing interval.
