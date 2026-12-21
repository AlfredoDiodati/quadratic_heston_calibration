# empirical/distance.py

Checks whether the 2020 market surfaces lie inside the region of the simulated training surfaces: RMSE to
the nearest training draw (SPX, VIX, joint) against the same distance for simulated test draws, and the
percentile of simple features of the market surfaces among the training draws. Output in
`out/empirical/<scale>/distance/`: `distance_report.txt`, `nearest_training_draw.csv`, `nearest_distance.html`,
`features.html`. With 8,000 draws in 15 dimensions the nearest-draw distance is coarse (0.030 in SPX implied
vol even for simulated test draws), so the feature percentiles are the sharper diagnostic.
