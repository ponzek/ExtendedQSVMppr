# A Controlled Cross-Framework Benchmark of Angle Scaling, Circuit Equivalence, and Kernel Runtime in Quantum Support Vector Machines

**Karina Ponze · Kean University**

How much does the angle multiplier change a quantum kernel classifier when the training data, circuit and simulator workflow stay fixed? This study compares Qiskit, PennyLane and Cirq on MNIST digits 0 and 1 using exact statevector simulation.

## Explore the Springer extension

For the audited Figure 1, see the [plot generator](benchmark/plot_accuracy_by_size.py) and [verification results](benchmark/results/R1_verification.md). The earlier 700-example plot remains in the archived analysis. Start with [Results and figures](benchmark/06_Results_and_Figures.ipynb) for the paper's tables and plots. The numbered notebooks contain executed output from the archived runs. Each notebook reads the underlying records and recalculates its summaries. The original simulation scripts and logs are included alongside them.

1. [Training-only preprocessing and the RBF baseline](benchmark/01_Preprocessing_and_Baseline.ipynb)
2. [Matched H+RY kernels](benchmark/02_Matched_HRY.ipynb)
3. [Matched ZZ kernels](benchmark/03_Matched_ZZ.ipynb)
4. [Exact statevector runtime](benchmark/04_Runtime.ipynb)
5. [Class separation and validation-selected scales](benchmark/05_Scale_Selection.ipynb)
6. [Reproduce the manuscript summaries](benchmark/06_Results_and_Figures.ipynb)

### Run locally

Clone this repository and open a numbered notebook in Jupyter using a Python 3 kernel. Run all cells with the default settings to audit the saved results offline. Keep the directory structure intact. The first five notebooks have a separate **RERUN** switch for running the corresponding Python experiment with MNIST. Follow the [Linux setup and complete experiment sequence](benchmark/README.md) for a fresh end-to-end run. Each notebook rerun starts from a separate copy of the archive.

The two unnumbered notebooks are optional validation and IBM hardware checks. The six [legacy notebooks](legacy/) preserve the earlier code with outputs cleared. Neither group supplies the revised tables. The archived CPU simulations require no IBM account.

## What changed when the angles were multiplied by π?

At 700 training and 300 test examples, the mean drop was **17.29 percentage points for H+RY** and **2.95 points for ZZ**. The classical RBF SVM averaged 99.43% on the same two-component splits. These results show no quantum advantage on this task.

| Two-qubit map | Accuracy at 1× | Accuracy at π× | Mean paired drop ± sample SD (points) |
|---|---:|---:|---:|
| H+RY, Qiskit reference | 72.52% | 55.24% | 17.29 ± 2.98 |
| Matched ZZ, all three frameworks | 54.19% | 51.24% | 2.95 ± 2.73 |

Figure 1 shows 63 paired comparisons. Each thin line connects the same split at scale 1 and scale π. Circles and squares mark seven-split means. Differences use unrounded scores. Test sets shared 1–16 examples across pairs of splits, so the SD describes the seven observed splits.

![Qiskit accuracy at both scales for 300, 500 and 700 training examples across three circuit configurations](benchmark/results/accuracy_by_size.png)

[Per-split accuracy](benchmark/results/paired_accuracy.csv) · [All sizes and dimensions](benchmark/results/paired_summary.csv) · [Split overlap](benchmark/results/split_overlap.csv)

## What did the timing measure?

Median seconds for generating states and assembling exact kernel overlaps on one CPU core, with seed 42, two qubits, scale 1× and three sequential repeats at 700/300. These timings exclude SVM fitting and hardware queues. Software versions and CPU choice affect the measurements.

| Map | Qiskit | PennyLane | Cirq |
|---|---:|---:|---:|
| H+RY | 0.1853 | 0.6170 | 0.5971 |
| ZZ | 0.3704 | 1.4907 | 1.0789 |

![Runtime repeats and medians across training sizes](benchmark/results/runtime_repeats.png)

[Timing data](benchmark/results/timing_repeats.csv) · [Medians](benchmark/results/timing_summary.csv) · [Separate sampled fidelity profile](benchmark/QSVM_Runtime_Benchmark/compute_uncompute_profile.txt)

## Reproduce the work

Run `python benchmark/check_manuscript.py` from the repository root to check the tables against saved logs using only the Python standard library. See the [experiment guide](benchmark/README.md) for dataset checks, reruns and figure generation.

The experiment pools the Keras MNIST partitions and uses seeds 42–48 with train/test sizes 300/150, 500/250 and 700/300. Each split fits StandardScaler and PCA on its selected training rows. H+RY uses two and four components. ZZ uses two. The [scale sweep](benchmark/results/README.md) is exploratory because it reuses previously analyzed outer splits.

## Validation and exploratory results

All 252 H+RY and 126 ZZ fixed-scale runs met the kernel tolerance of 1e-10. Cirq differed from Qiskit on one H+RY prediction in each of two smaller runs. The [H+RY notebook](benchmark/02_Matched_HRY.ipynb) identifies the seeds.

Five-fold validation on the training data selected 0.05 in 13 of 14 map–split combinations. Mean held-out accuracy was **99.48% for H+RY** and **97.05% for ZZ**. The H+RY and default RBF classifiers made 11 and 12 errors respectively across 2,100 prediction events. Some images recur across splits. The sweep used previously examined splits, and 0.05 was the smallest candidate.

[Fold scores](benchmark/results/scale_validation.csv) · [Selected scales](benchmark/results/selected_scales.csv) · [Framework agreement](benchmark/tuned/tuned_framework_results.csv) · [Class separation](benchmark/results/kernel_diagnostic.csv)

## Relationship to earlier work

This project grew out of Qubit by Qubit and extends the [IEEE DCAS conference study](https://doi.org/10.1109/DCAS69364.2026.11544994). The [original files](legacy/) preserve the earlier experiments. Their comparisons mixed angle multipliers, different circuits labeled ZZ and different fidelity workflows. The earlier scaler also used observations outside the training split. The controlled experiments address these issues. The multiplier is an explicit choice in the experiment code.

The journal revision is a separate manuscript. The conference DOI identifies the earlier paper.
