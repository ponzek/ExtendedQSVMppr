"""Sequential CPU timing of matched simulator workflows."""
import argparse
import cProfile
import hashlib
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from qsvm_kernel_check import qiskit_states, pennylane_states, cirq_states
from check_zz import qiskit, pennylane, cirq_state

parser = argparse.ArgumentParser()
parser.add_argument("mnist", type=Path)
args = parser.parse_args()
with np.load(args.mnist) as data:
    y = np.concatenate([data["y_train"], data["y_test"]])
    mask = y < 2
    X = np.concatenate([data["x_train"], data["x_test"]])[mask].reshape(sum(mask), -1)
    y = y[mask]
prepare = runpy.run_path(str(Path(__file__).with_name("700_SVM_QSVM_Train_Only.py")))["prepare_data"]
log = Path("runtime.jsonl")

def record(**data):
    with log.open("a") as out:
        out.write(json.dumps(data) + "\n")

record(status="setup", dataset_sha256=hashlib.sha256(args.mnist.read_bytes()).hexdigest(),
       seed=42, platform=platform.platform(), affinity=sorted(os.sched_getaffinity(0)),
       cpu=next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")),
       versions={p: version(p) for p in ("qiskit","pennylane","cirq-core","numpy","scikit-learn")},
       threads={k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS")})
maps = {
    "H+RY": (qiskit_states, pennylane_states, cirq_states),
    "ZZ": (lambda x: [qiskit(t) for t in x],
           lambda x: [pennylane(t, True) for t in x],
           lambda x: [cirq_state(t, True) for t in x]),
}
for size, test_size in ((300,150), (500,250), (700,300)):
    prepare.__globals__.update(N_TRAIN=size,N_TEST=test_size,N_PCA=2)
    train, _, test, _, *_ = prepare(X,y,42)
    features = np.concatenate([train,test])
    for name, simulators in maps.items():
        for rep in range(3):
            for i in range(3):
                index = (i + rep) % 3
                backend = ("Qiskit", "PennyLane", "Cirq")[index]
                config = dict(size=size,test_size=test_size,map=name,rep=rep,backend=backend)
                compute = simulators[index]
                try:
                    compute(features[:2])
                    start = perf_counter()
                    states = np.asarray(compute(features))
                    prepared = perf_counter()
                    k = np.abs(states[:size].conj() @ states[:size].T)**2
                    t = np.abs(states[size:].conj() @ states[:size].T)**2
                    stop = perf_counter()
                    assert np.isfinite(k).all() and np.isfinite(t).all()
                    record(**config,status="pass",state_seconds=prepared-start,
                           overlap_seconds=stop-prepared,total_seconds=stop-start)
                except Exception as exc:
                    record(**config,status="error",reason=repr(exc))

try:
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    from qiskit.primitives import StatevectorSampler
    from qiskit_machine_learning.state_fidelities import ComputeUncompute
    from qiskit_machine_learning.kernels import FidelityQuantumKernel

    prepare.__globals__.update(N_TRAIN=300,N_TEST=150,N_PCA=2)
    train, _, test, _, *_ = prepare(X,y,42)
    x = ParameterVector("x",2)
    circuit = QuantumCircuit(2)
    circuit.h([0,1])
    for i in range(2):
        circuit.ry(x[i],i)
    kernel = FidelityQuantumKernel(feature_map=circuit,
                                   fidelity=ComputeUncompute(sampler=StatevectorSampler(seed=42)))
    start = perf_counter()
    with cProfile.Profile() as profile:
        k = kernel.evaluate(train[:24])
        t = kernel.evaluate(test[:12],train[:24])
    elapsed = perf_counter()-start
    import pstats
    with open("compute_uncompute_profile.txt","w") as out:
        pstats.Stats(profile,stream=out).strip_dirs().sort_stats("cumulative").print_stats(35)
    record(status="pass",backend="ComputeUncompute",size=24,test_size=12,
           elapsed=elapsed,shots=1024,version=version("qiskit-machine-learning"),
           train_shape=list(k.shape),test_shape=list(t.shape))
except Exception as exc:
    record(status="error",backend="ComputeUncompute",reason=repr(exc))
