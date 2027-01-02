"""Serve Olympus emulators and test functions to ``optimizer_benchmark.py``.

Olympus's emulators need TensorFlow 1.15 (Python 3.7), so this runs in its own
container and answers JSON-line requests on a Unix socket, one client at a time::

    python olympus_bridge.py SOCKET_PATH

``{"init": NAME}`` loads a benchmark and returns its reference values and noise
scale; ``{"x": [[...], ...], "seed": S}`` returns the noisy and noise-free values at
the given inputs (Olympus parameter order, categoricals as strings).

Emulators return one draw of the Bayesian neural network weights per call, which is
Olympus's default stochastic output and is used as the noisy value; the noise-free
value is the mean of ``N_MEAN`` draws. Test functions get Olympus's GaussianNoise with
a scale of 10% of the standard deviation of the function over uniform random inputs.
"""
import json
import os
import socket
import sys
import tempfile

import numpy as np

os.environ.setdefault("OLYMPUS_SCRATCH", tempfile.mkdtemp(prefix="olympus_"))  # image is read-only
from olympus.datasets import Dataset
from olympus.emulators import Emulator
from olympus.noises import GaussianNoise
from olympus.surfaces import Surface

SURFACES = {"branin": ("Branin", 2), "levy": ("Levy", 6), "styblinski_tang": ("StyblinskiTang", 23)}
N_MEAN = 100
bench = {}


def load(name):
    bench.clear()
    bench["name"] = name
    if name in SURFACES:
        kind, dim = SURFACES[name]
        surface = Surface(kind=kind, param_dim=dim)
        f = np.asarray(surface.run(np.random.RandomState(0).uniform(size=(10000, dim)))).ravel()
        bench.update(surface=surface, noise=GaussianNoise(scale=0.1 * f.std()))
        minima = [float(np.ravel(m["value"])[0]) for m in surface.minima]
        return {"noise_scale": 0.1 * f.std(), "known_optimum": min(minima), "uniform_std": f.std()}
    bench["emulator"] = Emulator(dataset=name, model="BayesNeuralNet")
    data = Dataset(kind=name)
    X = data.data[data.feature_names].values.tolist()
    target = data.target_names[0]
    return {
        "target": target,
        "n_dataset": len(X),
        "dataset_measured": data.data[target].tolist(),
        "dataset_emulated": np.asarray(bench["emulator"].run(X, num_samples=N_MEAN)[0][:, 0], dtype=float).tolist(),
    }


def evaluate(x, seed):
    if "surface" in bench:
        clean = np.asarray(bench["surface"].run(np.array(x, dtype=float))).ravel()
        np.random.seed(seed)
        noisy = np.array([bench["noise"]._add_noise(v) for v in clean])
    else:
        # one weight draw per point, as when the points are run one at a time
        noisy = np.array([bench["emulator"].run([xi], num_samples=1)[0][0, 0] for xi in x], dtype=float)
        clean = np.asarray(bench["emulator"].run(x, num_samples=N_MEAN)[0][:, 0], dtype=float)
    return {"observed": noisy.tolist(), "noise_free": clean.tolist()}


path = sys.argv[1]
if os.path.exists(path):
    os.remove(path)
server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
server.bind(path)
server.listen(1)
while True:
    conn, _ = server.accept()
    stream = conn.makefile("rw")
    for line in stream:
        request = json.loads(line)
        if "init" in request:
            reply = load(request["init"]) if request["init"] != bench.get("name") else bench["info"]
            bench["info"] = reply
        else:
            reply = evaluate(request["x"], request["seed"])
        stream.write(json.dumps(reply, default=float) + "\n")
        stream.flush()
    stream.close()
    conn.close()
