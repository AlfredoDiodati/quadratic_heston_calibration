# montecarlo/train.py

Trains NN_SPX^MtP, NN_VIX^MtP (15 -> 60) and NN_(SPX,VIX)^PtM (120 -> 15) and writes them to
`out/montecarlo/networks/<scale>/`, with `train_report.txt` and `train_loss.html`.

Implied vols that could not be inverted (nan) are handled differently per network. In the toy training set
15% of draws have at least one: SPX failures hit every strike of exploding draws (spot vol well above 100%),
VIX failures hit only k = -0.1, -0.05, -0.03 in draws whose VIX distribution is so narrow that those puts never
pay in 10,000 paths. The MtP networks train on every draw with the missing points left out of the loss, so
low vol-of-vol regimes are not removed. The PtM network needs whole surfaces as input and trains on complete
draws only.

A network is reused when its cached copy was trained on byte-identical data files with the same options;
`--refit` forces training.

See "Discrepancies with the paper" in docs/README.md.
