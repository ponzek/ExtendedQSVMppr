# Two-qubit ZZ kernel validation

Run python check_zz.py with Qiskit, PennyLane, Cirq and NumPy. The original gate sequences come from the submitted benchmark repository's 700_SVM_QSVM_AllFrameworks.py. The check evaluates exact simulated state overlaps for four reference inputs and three query inputs. Each framework receives the same feature values in each scaling condition.

The original PennyLane and Cirq circuits use one initial Hadamard layer followed by two RZ–CZ–RZ blocks. Since the RZ and CZ operations commute and CZ squared is the identity, the two CZ gates cancel. Qiskit's original map repeats the Hadamard layer and includes a data-dependent two-qubit phase.

The matched circuit repeats two layers. Each layer applies H on both qubits, phase P(2x_i) to qubit i, then CX(0,1), P(2(pi-x_0)(pi-x_1)) on qubit 1, and CX(0,1). Here x denotes values after the selected multiplier. Qiskit's built-in map is the reference.

The JSONL contains kernels, package versions, all pairwise differences, and pass or mismatch status at a tolerance of 1e-10. This isolated diagnostic tests circuit definitions. The historical benchmark additionally used unequal angle scaling and a different Qiskit kernel-estimation path. No classification or hardware runs are included.
