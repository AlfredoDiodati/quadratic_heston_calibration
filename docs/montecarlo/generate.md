# montecarlo/generate.py

Draws (omega, z0) uniformly in the box and writes Monte-Carlo surfaces to `data/synthetic/<scale>/<split>.npz`
(arrays omega, z0, iv_spx, iv_vix of shape draws x 4 x 15, half_ci_spx, half_ci_vix, vix_future) and the
spec, bounds and kernel weights to `spec.json`. Seeds: parameters of split s from seed s (train 0,
validation 1, test 2); Monte Carlo of draw j of split s from seed s * 10^7 + j. Chunks of 500 draws in
`chunks/` let an interrupted run resume. Log: `out/montecarlo/generate_<scale>_log.txt`, which also counts
draws with an implied vol that could not be inverted (these are dropped when the data are read).
