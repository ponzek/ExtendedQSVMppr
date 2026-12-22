"""Check exact H+RY fidelity kernels on fixed inputs without loading MNIST."""
import json
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import numpy as np

TRAIN = np.array([[0.0, 0.0], [0.27, -0.71], [1.2, 0.45], [-1.5, 2.1]])
TEST = np.array([[0.6, -0.3], [-0.2, 1.7], [2.0, -1.3]])
TOLERANCE = 1e-10
LOG = Path(__file__).with_name("qsvm_kernel_attempts.jsonl")


def qiskit_states(inputs):
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector

    states = []
    for features in inputs:
        circuit = QuantumCircuit(len(features))
        for wire, angle in enumerate(features):
            circuit.h(wire)
            circuit.ry(angle, wire)
        states.append(Statevector.from_instruction(circuit).data)
    return np.asarray(states)


def pennylane_states(inputs):
    import pennylane as qml

    @qml.qnode(qml.device("default.qubit", wires=inputs.shape[1]))
    def circuit(features):
        for wire, angle in enumerate(features):
            qml.Hadamard(wires=wire)
            qml.RY(angle, wires=wire)
        return qml.state()

    return np.asarray([circuit(features) for features in inputs])


def cirq_states(inputs):
    import cirq

    wires = cirq.LineQubit.range(inputs.shape[1])
    simulator = cirq.Simulator(dtype=np.complex128)
    states = []
    for features in inputs:
        circuit = cirq.Circuit(cirq.H.on_each(*wires))
        circuit.append(cirq.ry(angle).on(wire) for wire, angle in zip(wires, features))
        states.append(simulator.simulate(circuit, qubit_order=wires).final_state_vector)
    return np.asarray(states)


def analytic_kernel(left, right):
    half_differences = (left[:, None, :] - right[None, :, :]) / 2
    return np.prod(np.cos(half_differences) ** 2, axis=-1)


def numpy_states(inputs):
    half = inputs / 2
    qubits = np.stack((np.cos(half) - np.sin(half),
                       np.cos(half) + np.sin(half)), axis=-1) / np.sqrt(2)
    return (qubits[:, 0, :, None] * qubits[:, 1, None, :]).reshape(-1, 4)


def main():
    batch = uuid4().hex
    failed = False
    for label, factor in (("1x", 1.0), ("pi", np.pi)):
        train, test = TRAIN * factor, TEST * factor
        for states in (numpy_states, qiskit_states, pennylane_states, cirq_states):
            result = dict(batch_id=batch, attempt_id=uuid4().hex,
                          timestamp=datetime.now(timezone.utc).isoformat(),
                          backend=states.__name__, scale=label, atol=TOLERANCE)
            try:
                package = {"numpy": "numpy", "qiskit": "qiskit", "pennylane": "pennylane",
                           "cirq": "cirq-core"}[states.__name__.removesuffix("_states")]
                result["package_version"] = version(package)
                vectors = states(np.concatenate((train, test)))
                train_vectors = vectors[:len(train)]
                test_vectors = vectors[len(train):]
                kernels = {
                    "train": np.abs(train_vectors.conj() @ train_vectors.T) ** 2,
                    "test": np.abs(test_vectors.conj() @ train_vectors.T) ** 2,
                }
                references = {"train": analytic_kernel(train, train),
                              "test": analytic_kernel(test, train)}
                result["max_abs_error"] = {
                    key: float(np.max(np.abs(matrix - references[key])))
                    for key, matrix in kernels.items()
                }
                result["kernels"] = {key: matrix.tolist() for key, matrix in kernels.items()}
                result["status"] = "pass" if all(
                    error <= TOLERANCE for error in result["max_abs_error"].values()
                ) else "kernel_mismatch"
            except Exception as error:
                result.update(status="error", reason=f"{type(error).__name__}: {error}")
            with LOG.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(result) + "\n")
            print(label, result["backend"], result["status"],
                  result.get("max_abs_error", result.get("reason")))
            failed |= result["status"] != "pass"
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
