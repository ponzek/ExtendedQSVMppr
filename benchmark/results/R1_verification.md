# Final R1 numerical verification

**PASS.** The archived results agree with the checked values in Tables 1 and 2 and the supporting analyses in Sections 4.1–4.3 of `QSVM_R1_Final.pdf`. This check uses [archived outputs](https://github.com/ponzek/ExtendedQSVMppr/commit/e0d04db0cfde5bfa229c67e6fc56d5edde0d6190). It does not rerun simulations or measure new runtimes.

## Final PDF fingerprints

| Copy of QSVM_R1_Final.pdf | SHA-256 |
| --- | --- |
| Saved final PDF | `d2e160a2903ddf7acf740acd599711eb791b9860984f2bab30e6abcc61923f57` |
| Direct LaTeX export before storage | `cffcb1d14afce3081bcb20c6dc4c52b2b400850974906759d3acd32547f76a7c` |

The two files differ at the byte level. All 15 pages rendered identically in PyMuPDF at default resolution, and both files produced identical extracted text. All 12 numerical entries in Tables 1 and 2 were checked against the saved final PDF. These PDF checks were performed separately from the repository script. The manuscript is not included in this commit.

From the repository root, run `python benchmark/check_manuscript.py` with Python 3.9+ and the standard library. This runs the original verifier and checks additional values transcribed from the manuscript.

At 700 training examples and two qubits, the mean paired accuracy drops were 17.29 percentage points for H+RY and 2.95 for ZZ. Each drop uses unrounded split accuracies. Across 2,100 prediction events, tuned H+RY made 11 errors and the default RBF model made 12. The test subsets overlap across splits.

## Figure 1 and profiling checks

The [generator](../plot_accuracy_by_size.py) reproduced the [archived PNG](accuracy_by_size.png) byte for byte using Matplotlib 3.10.8 and pandas 2.2.3. All 63 pairs were present (three circuit configurations × three sizes × seven seeds). During this audit, the 3000 × 1200 RGB pixels matched the image embedded on page 9 of the saved final PDF. The automated check validates the archived PNG checksum and numerical values. It does not read the private PDF.

The sampled Qiskit trace recorded 1.767 s in the sampler routine, including 0.427 s of circuit preprocessing, and 0.867 s in count extraction. These cumulative times overlap.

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
_run_pub cumulative seconds: [1.767]
_preprocess_circuit cumulative seconds: [0.427]
get_counts cumulative seconds: [0.867]
Final Figure 1 SHA-256: 7aa5bf3a7a621c87d7924c446d749b1e5a4993efd1fa24fc62748e60722034b8
PASS: checked final R1 values and Figure 1 agree with the archive.
```
