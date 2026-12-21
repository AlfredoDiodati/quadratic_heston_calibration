# model/network.py

JAX multilayer perceptrons (Table 3.1): 7 hidden layers of 25 units with SiLU, linear output, Adam at 0.001
halved every 10 epochs, mini-batch 128, at most 150 epochs, early stopping after 5 epochs without a better
validation loss, keeping the best epoch. `fit` takes already scaled arrays; `scale_inputs` maps the sampling
box to [-1, 1]; implied vols are standardised by their training mean and standard deviation, stored with the
weights by `save` (weights `.npz`, history and options `.json`). `load_or_fit(path, metadata, train, refit)` reloads
a saved network when its stored metadata (data fingerprint and options) equals `metadata`, and otherwise
runs `train()` and saves the result; every training script caches through it.
