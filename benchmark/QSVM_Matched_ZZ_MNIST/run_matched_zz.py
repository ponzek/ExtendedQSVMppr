"""Matched two-qubit ZZ statevector benchmark. Supply a Keras-format MNIST NPZ."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import runpy
from time import perf_counter
from uuid import uuid4

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from check_zz import qiskit, pennylane, cirq_state

def qiskit_states(inputs):
    return np.array([qiskit(x) for x in inputs])

def pennylane_states(inputs):
    return np.array([pennylane(x, True) for x in inputs])

def cirq_states(inputs):
    return np.array([cirq_state(x, True) for x in inputs])


parser = argparse.ArgumentParser()
parser.add_argument("mnist", type=Path)
parser.add_argument("--seeds", nargs="+", type=int, default=list(range(42, 49)))
parser.add_argument("--sizes", nargs="+", type=int, default=[300, 500, 700])
parser.add_argument("--components", type=int, choices=(2,), default=2)
args = parser.parse_args()
batch = uuid4().hex
log = Path("matched_zz_attempts.jsonl")

def record(**fields):
    with log.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(batch=batch, attempt_id=uuid4().hex, components=args.components, **fields)) + "\n")

try:
    benchmark = Path(__file__).with_name("700_SVM_QSVM_Train_Only.py")
    prepare = runpy.run_path(str(benchmark))["prepare_data"]
    with np.load(args.mnist) as dataset:
        # Combine the canonical partitions before creating the study's seeded splits.
        labels = np.concatenate((dataset["y_train"], dataset["y_test"]))
        mask = labels < 2
        ids = np.flatnonzero(mask)
        X = np.concatenate((dataset["x_train"], dataset["x_test"]))[mask].reshape(len(ids), -1)
        y = labels[mask]
    record(status="setup", dataset_sha256=hashlib.sha256(args.mnist.read_bytes()).hexdigest(),
           execution="exact_statevector_simulation",
           versions={p: version(p) for p in ("qiskit", "pennylane", "cirq-core", "numpy", "scikit-learn")})
except Exception as exc:
    record(status="error", stage="setup", reason=repr(exc))
    raise

for size in args.sizes:
    test_size = {300: 150, 500: 250, 700: 300}[size]
    prepare.__globals__.update(N_TRAIN=size, N_TEST=test_size, N_PCA=args.components)
    for seed in args.seeds:
        config = dict(size=size, test_size=test_size, seed=seed)
        try:
            train, test = train_test_split(ids, test_size=.3, random_state=seed, stratify=y)
            A, b, C, d, *_ = prepare(X, y, seed)
            record(**config, status="split", train_ids=train[:size].tolist(), test_ids=test[:test_size].tolist())
        except Exception as exc:
            record(**config, status="error", stage="preprocessing", reason=repr(exc))
            continue
        try:
            prediction = SVC().fit(A, b).predict(C)
            record(**config, status="pass", backend="RBF", accuracy=float(np.mean(prediction == d)))
        except Exception as exc:
            record(**config, status="error", backend="RBF", reason=repr(exc))
        for label, multiplier in (("1x", 1), ("pi", np.pi)):
            a, c = A * multiplier, C * multiplier
            reference_train = reference_test = None
            for states in (qiskit_states, pennylane_states, cirq_states):
                trial = dict(config, backend=states.__name__, scale=label)
                try:
                    start = perf_counter()
                    vectors = states(np.concatenate((a, c)))
                    state_seconds = perf_counter() - start
                    train_states, test_states = vectors[:size], vectors[size:]
                    start = perf_counter()
                    k = np.abs(train_states.conj() @ train_states.T) ** 2
                    t = np.abs(test_states.conj() @ train_states.T) ** 2
                    overlap_seconds = perf_counter() - start
                    if states is qiskit_states:
                        reference_train, reference_test = k, t
                    error = float(max(np.max(abs(k-reference_train)), np.max(abs(t-reference_test))))
                    timing = dict(max_kernel_error=error, state_seconds=state_seconds, overlap_seconds=overlap_seconds)
                    if not np.isfinite(error) or error > 1e-10:
                        record(**trial, **timing, status="kernel_mismatch")
                        continue
                    prediction = SVC(kernel="precomputed").fit(k, b).predict(t)
                    record(**trial, **timing, status="pass", accuracy=float(np.mean(prediction == d)),
                           predictions=prediction.tolist())
                except Exception as exc:
                    record(**trial, status="error", reason=repr(exc))
print(batch, log)
