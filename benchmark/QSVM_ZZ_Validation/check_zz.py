"""Compare original gate sequences and validate a matched two-qubit ZZ map."""
from itertools import combinations
from importlib.metadata import version
import json
from pathlib import Path
from uuid import uuid4

import cirq
import numpy as np
import pennylane as qml
from qiskit.circuit.library import zz_feature_map
from qiskit.quantum_info import Statevector

INPUTS = np.array([[0, 0], [.27, -.71], [1.2, .45], [-1.5, 2.1],
                   [.6, -.3], [-.2, 1.7], [2, -1.3]])
TOL = 1e-10
WIRES = cirq.LineQubit.range(2)
SIM = cirq.Simulator(dtype=np.complex128)
MAP = zz_feature_map(2, reps=2)

def qiskit(x):
    return Statevector.from_instruction(MAP.assign_parameters(x)).data

@qml.qnode(qml.device("default.qubit", wires=2))
def pennylane(x, matched):
    if not matched:
        for i in range(2):
            qml.Hadamard(wires=i)
    for _ in range(2):
        if matched:
            for i in range(2):
                qml.Hadamard(wires=i)
                qml.PhaseShift(2*x[i], wires=i)
            qml.CNOT(wires=[0, 1])
            qml.PhaseShift(2*(np.pi-x[0])*(np.pi-x[1]), wires=1)
            qml.CNOT(wires=[0, 1])
        else:
            for i in range(2):
                qml.RZ(x[i], wires=i)
            qml.CZ(wires=[0, 1])
            for i in range(2):
                qml.RZ(x[i], wires=i)
    return qml.state()

def cirq_state(x, matched):
    circuit = cirq.Circuit()
    if not matched:
        circuit.append(cirq.H.on_each(*WIRES))
    for _ in range(2):
        if matched:
            circuit.append(cirq.H.on_each(*WIRES))
            circuit.append((cirq.Z**(2*a/np.pi)).on(w) for a, w in zip(x, WIRES))
            circuit.append(cirq.CNOT(*WIRES))
            circuit.append((cirq.Z**(2*np.prod(np.pi-x)/np.pi)).on(WIRES[1]))
            circuit.append(cirq.CNOT(*WIRES))
        else:
            circuit.append(cirq.rz(a).on(w) for a, w in zip(x, WIRES))
            circuit.append(cirq.CZ(*WIRES))
            circuit.append(cirq.rz(a).on(w) for a, w in zip(x, WIRES))
    return SIM.simulate(circuit, qubit_order=WIRES).final_state_vector

def kernels(states):
    states = np.asarray(states)
    train = states[:4]
    return {"train": np.abs(train.conj() @ train.T)**2,
            "test": np.abs(states[4:].conj() @ train.T)**2}

def main():
    batch = uuid4().hex
    with Path(__file__).with_name("zz_attempts.jsonl").open("a") as out:
        def record(**data):
            out.write(json.dumps(dict(batch=batch, **data)) + "\n")
            out.flush()

        record(status="setup", inputs=INPUTS.tolist(), train_count=4, tolerance=TOL,
               versions={name: version(name) for name in ("qiskit", "pennylane", "cirq-core", "numpy")})
        for matched in (False, True):
            for scale in (1., np.pi):
                config = dict(mode="matched" if matched else "original", scale=scale)
                results = {}
                for name, simulator in (("Qiskit", qiskit),
                                        ("PennyLane", lambda x: pennylane(x, matched)),
                                        ("Cirq", lambda x: cirq_state(x, matched))):
                    try:
                        results[name] = kernels([simulator(x) for x in INPUTS*scale])
                        record(**config, backend=name, status="computed",
                               kernels={k: m.tolist() for k, m in results[name].items()})
                    except Exception as exc:
                        record(**config, backend=name, status="error", reason=repr(exc))
                        raise
                for a, b in combinations(results, 2):
                    delta = {k: float(np.max(np.abs(m-results[b][k]))) for k, m in results[a].items()}
                    passed = all(d <= TOL for d in delta.values())
                    record(**config, backends=[a,b], status="pass" if passed else "kernel_mismatch",
                           max_abs_error=delta)
                    print(config, a, b, delta)
                    if matched:
                        assert passed

if __name__ == "__main__":
    main()
