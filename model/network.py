"""Multilayer perceptrons of Section 3 and their training (JAX).

Table 3.1: hidden layers of equal width followed by SiLU, linear output, Adam with learning rate 0.001
halved every 10 epochs, mini-batch 128, at most 150 epochs, early stopping after 5 epochs without
improvement of the validation loss (the parameters of the best validation epoch are kept).
Targets may contain nan (an implied vol that could not be inverted); those entries are left out of the loss.
The differential network of Section 4.1 uses 4 hidden layers of 20 units, 20 epochs, learning rate halved
every 5 epochs, and no early stopping.
Inputs and outputs are scaled outside the network: parameters to [-1, 1] by their sampling box,
implied vols by their training mean and standard deviation.
This module never imports the simulator; it only reads arrays.
"""
import json
import pathlib

import jax
import jax.numpy as jnp
import numpy as np
import optax

jax.config.update("jax_enable_x64", True)

DEFAULT_OPTIONS = {
    "hidden_layers": 7,
    "hidden_width": 25,
    "max_epochs": 150,
    "patience": 5,
    "learning_rate": 1e-3,
    "decay_every": 10,
    "decay_factor": 0.5,
    "batch_size": 128,
    "seed": 0,
}

DML_OPTIONS = DEFAULT_OPTIONS | {
    "hidden_layers": 4,
    "hidden_width": 20,
    "max_epochs": 20,
    "patience": 20,
    "decay_every": 5,
}


def init(key, sizes):
    params = []
    for key_layer, (n_in, n_out) in zip(jax.random.split(key, len(sizes) - 1), zip(sizes[:-1], sizes[1:])):
        limit = np.sqrt(6.0 / (n_in + n_out))
        params.append({"W": jax.random.uniform(key_layer, (n_in, n_out), minval=-limit, maxval=limit), "b": jnp.zeros(n_out)})
    return params


def apply(params, x):
    for layer in params[:-1]:
        x = jax.nn.silu(x @ layer["W"] + layer["b"])
    return x @ params[-1]["W"] + params[-1]["b"]


def _mse(params, x, y):
    """Mean squared error over the finite targets only; missing targets (nan) carry no weight."""
    observed = jnp.isfinite(y)
    residual = jnp.where(observed, apply(params, x) - jnp.where(observed, y, 0.0), 0.0)
    return jnp.sum(residual ** 2) / jnp.maximum(jnp.sum(observed), 1)


def _differential_loss(params, x, y, dydx, derivative_weights):
    """Equation (4.6): squared error on the values plus weighted squared error on the derivative of the
    mean output with respect to the inputs (the label is the mean of the pathwise derivatives)."""
    value_loss = jnp.mean((apply(params, x) - y) ** 2)
    gradient = jax.vmap(jax.grad(lambda x_one: jnp.mean(apply(params, x_one[None, :]))))(x)
    return value_loss + jnp.mean(derivative_weights * (gradient - dydx) ** 2)


def _train(loss, train_arrays, validation_arrays, n_outputs, options):
    """Adam with a staircase learning rate, mini-batches, early stopping; keeps the best validation epoch."""
    train_arrays = tuple(jnp.asarray(a) for a in train_arrays)
    validation_arrays = tuple(jnp.asarray(a) for a in validation_arrays)
    n_train = train_arrays[0].shape[0]
    batch_size = options["batch_size"]
    steps_per_epoch = n_train // batch_size
    sizes = [train_arrays[0].shape[1]] + [options["hidden_width"]] * options["hidden_layers"] + [n_outputs]
    key_init, key_shuffle = jax.random.split(jax.random.PRNGKey(options["seed"]))
    params = init(key_init, sizes)
    schedule = optax.exponential_decay(
        options["learning_rate"], options["decay_every"] * steps_per_epoch, options["decay_factor"], staircase=True,
    )
    optimizer = optax.adam(schedule)
    opt_state = optimizer.init(params)

    @jax.jit
    def _epoch(params, opt_state, key):
        order = jax.random.permutation(key, n_train)[: steps_per_epoch * batch_size]
        batches = order.reshape(steps_per_epoch, batch_size)

        def _step(carry, batch):
            params, opt_state = carry
            value, grads = jax.value_and_grad(loss)(params, *(a[batch] for a in train_arrays))
            updates, opt_state = optimizer.update(grads, opt_state, params)
            return (optax.apply_updates(params, updates), opt_state), value

        (params, opt_state), losses = jax.lax.scan(_step, (params, opt_state), batches)
        return params, opt_state, losses.mean(), loss(params, *validation_arrays)

    best = {"validation_loss": np.inf, "params": params, "epoch": -1}
    history = {"train_loss": [], "validation_loss": []}
    for epoch in range(options["max_epochs"]):
        key_shuffle, key_epoch = jax.random.split(key_shuffle)
        params, opt_state, train_loss, validation_loss = _epoch(params, opt_state, key_epoch)
        history["train_loss"].append(float(train_loss))
        history["validation_loss"].append(float(validation_loss))
        if validation_loss < best["validation_loss"]:
            best = {"validation_loss": float(validation_loss), "params": params, "epoch": epoch}
        elif epoch - best["epoch"] >= options["patience"]:
            break
    return {
        "params": best["params"],
        "best_epoch": best["epoch"],
        "n_epochs": len(history["train_loss"]),
        "stopped_early": len(history["train_loss"]) < options["max_epochs"],
        "history": history,
        "options": options,
    }


def fit(x_train, y_train, x_validation, y_validation, options=None):
    """Trains one MLP on already scaled data by mean squared error."""
    options = DEFAULT_OPTIONS | (options or {})
    return _train(_mse, (x_train, y_train), (x_validation, y_validation), y_train.shape[1], options)


def fit_differential(x_train, y_train, dydx_train, x_validation, y_validation, dydx_validation, options=None):
    """Differential machine learning (Huge and Savine 2020) on already scaled data.

    dydx is the derivative of the mean of the scaled outputs with respect to the scaled inputs. Each input
    dimension of the derivative error is weighted by the inverse mean square of its label, so that every
    dimension counts the same.
    """
    options = DML_OPTIONS | (options or {})
    weights = 1.0 / np.maximum(np.mean(np.asarray(dydx_train) ** 2, axis=0), 1e-12)
    loss = lambda params, x, y, dydx: _differential_loss(params, x, y, dydx, weights)
    return _train(loss, (x_train, y_train, dydx_train), (x_validation, y_validation, dydx_validation), y_train.shape[1], options)


def scale_inputs(theta, bounds):
    return 2 * (theta - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0]) - 1


def unscale_inputs(u, bounds):
    return bounds[:, 0] + (u + 1) * (bounds[:, 1] - bounds[:, 0]) / 2


def save(path, fit_result, scaler, metadata):
    """Writes weights and scalers to path.npz and everything else to path.json."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"{name}{i}": np.asarray(layer[name]) for i, layer in enumerate(fit_result["params"]) for name in ("W", "b")}
    np.savez(path.with_suffix(".npz"), **arrays, **{key: np.asarray(value) for key, value in scaler.items()})
    summary = {key: fit_result[key] for key in ("best_epoch", "n_epochs", "stopped_early", "history", "options")}
    path.with_suffix(".json").write_text(json.dumps(summary | {"metadata": metadata}, indent=1))


def load(path):
    path = pathlib.Path(path)
    arrays = np.load(path.with_suffix(".npz"))
    n_layers = sum(key.startswith("W") for key in arrays.files)
    weight_names = {f"{name}{i}" for i in range(n_layers) for name in ("W", "b")}
    params = [{"W": jnp.asarray(arrays[f"W{i}"]), "b": jnp.asarray(arrays[f"b{i}"])} for i in range(n_layers)]
    scaler = {key: arrays[key] for key in arrays.files if key not in weight_names}
    return {"params": params, "scaler": scaler} | json.loads(path.with_suffix(".json").read_text())


def load_or_fit(path, metadata, train, refit=False):
    """The network saved at path when it was trained with the same metadata (data fingerprint, options),
    otherwise train() -> (fit_result, scaler) is run and its result saved there."""
    path = pathlib.Path(path)
    if not refit and path.with_suffix(".json").exists() and json.loads(path.with_suffix(".json").read_text())["metadata"] == metadata:
        return load(path)
    fit_result, scaler = train()
    save(path, fit_result, scaler, metadata)
    return load(path)
