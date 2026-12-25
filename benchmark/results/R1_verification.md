# R1 numerical verification

**PASS.** The archived results agree with the checked values in Tables 1 and 2 and the supporting analyses in Sections 4.1–4.3. The script compares against values transcribed from QSVM_R1.pdf (SHA-256 `866a0b3d4ef88b8de83bf530ec7a8088de58563aef68c95b708039975451baf3`). It runs the original verifier first. This is a consistency check of [archived outputs](https://github.com/ponzek/ExtendedQSVMppr/commit/e0d04db0cfde5bfa229c67e6fc56d5edde0d6190). It does not regenerate simulations or measure new runtimes.

From the repository root, run `python benchmark/check_manuscript.py` with Python 3.9+ and the standard library.

At 700 training examples and two qubits, the mean paired accuracy drops were 17.29 percentage points for H+RY and 2.95 for ZZ. Each drop uses unrounded split accuracies. Across 2,100 prediction events, tuned H+RY made 11 errors and the default RBF model made 12. The test subsets overlap across splits.

## Recorded output

```text
H+RY (72.52, 55.24, 17.29, 2.98)
ZZ (54.19, 51.24, 2.95, 2.73)
('H+RY', 700, 'Cirq') 0.5971
('H+RY', 700, 'PennyLane') 0.6170
('H+RY', 700, 'Qiskit') 0.1853
('ZZ', 700, 'Cirq') 1.0789
('ZZ', 700, 'PennyLane') 1.4907
('ZZ', 700, 'Qiskit') 0.3704
Verified 63 accuracy pairs, the RBF baseline and 18 timing medians.
H+RY 2q 300 drop (pp): 20.29
H+RY 2q 500 drop (pp): 17.89
H+RY 2q 700 drop (pp): 17.29
H+RY 2q 700 means, SD, min, max: [72.52, 55.24, 2.98, 14.0, 22.67]
H+RY 4q 300 drop (pp): 26.38
H+RY 4q 500 drop (pp): 24.91
H+RY 4q 700 drop (pp): 22.95
H+RY 4q 700 means, SD, min, max: [79.71, 56.76, 5.81, 16.33, 32.33]
ZZ 2q 300 drop (pp): 3.24
ZZ 2q 500 drop (pp): 5.66
ZZ 2q 700 drop (pp): 2.95
ZZ 2q 700 means, SD, min, max: [54.19, 51.24, 2.73, 0.33, 8.0]
H+RY Qiskit/PennyLane/Cirq (s): [0.1853, 0.617, 0.5971]
ZZ Qiskit/PennyLane/Cirq (s): [0.3704, 1.4907, 1.0789]
H+RY count: 252
H+RY maximum error: 1.46e-14
H+RY prediction differences: [(2, 300, 44, 'pi', 'cirq_states', 1), (2, 500, 47, '1x', 'cirq_states', 1)]
ZZ count: 126
ZZ maximum error: 1.70e-12
ZZ prediction differences: []
RBF errors: 12
H+RY class gaps: [0.0724, 0.0043]
ZZ class gaps: [0.00266, 0.00036]
Selected scales: 14
H+RY seed 42 scale: (0.05, 0.05)
ZZ seed 42 scale: (0.05, 0.05)
H+RY seed 43 scale: (0.1, 0.1)
ZZ seed 43 scale: (0.05, 0.05)
H+RY seed 44 scale: (0.05, 0.05)
ZZ seed 44 scale: (0.05, 0.05)
H+RY seed 45 scale: (0.05, 0.05)
ZZ seed 45 scale: (0.05, 0.05)
H+RY seed 46 scale: (0.05, 0.05)
ZZ seed 46 scale: (0.05, 0.05)
H+RY seed 47 scale: (0.05, 0.05)
ZZ seed 47 scale: (0.05, 0.05)
H+RY seed 48 scale: (0.05, 0.05)
ZZ seed 48 scale: (0.05, 0.05)
H+RY Qiskit splits and accuracy: (7, 99.48)
Qiskit tuned errors: 11
H+RY PennyLane splits and accuracy: (7, 99.48)
PennyLane tuned errors: 11
H+RY Cirq splits and accuracy: (7, 99.48)
Cirq tuned errors: 11
ZZ Qiskit splits and accuracy: (7, 97.05)
ZZ PennyLane splits and accuracy: (7, 97.05)
ZZ Cirq splits and accuracy: (7, 97.05)
Tuned disagreements: 0
train_kernel_error: 4.66e-15
test_kernel_error: 4.88e-15
Profile train/test/shots/elapsed: (24, 12, 1024, 2.82)
Sampler calls: ['564']
PASS: checked R1 values agree with the archive.
```
