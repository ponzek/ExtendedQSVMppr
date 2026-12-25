# Reproducing the controlled benchmark

From the repository root, run `python benchmark/check_manuscript.py` (includes `verify_results.py`) to audit the saved results offline. It reads the raw JSONL logs and checks the paired CSV, reported accuracy statistics, RBF baseline and timing medians.

| Evidence | Source |
|---|---|
| Table 1 and Figure 1 | [H+RY](QSVM_Matched_Revision/) and [ZZ](QSVM_Matched_ZZ_MNIST/) logs, [paired figure](results/accuracy_by_size.png) |
| Table 2 and Figure 2 | [CPU timing](QSVM_Runtime_Benchmark/), [runtime figure](results/runtime_repeats.pdf) |
| Additional analyses | [Kernel diagnostics](results/kernel_diagnostic.csv), [scale selection](results/selected_scales.csv), [cross-framework check](tuned/tuned_framework_results.csv) |
| Small circuit checks | [H+RY](QSVM_HRY_Validation/), [ZZ](QSVM_ZZ_Validation/) |

## Fresh experiments

Use Linux for the CPU affinity and profiling steps. The commands below use Bash. The requirements record the simulator versions from the experiment logs. Auxiliary packages are unpinned. Use a compatible Python environment and check package availability before running. The historical analysis environment is documented in [results](results/README.md).

Download [Keras MNIST](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz) as `mnist.npz` in the repository root. The file should contain x_train, y_train, x_test and y_test. The following steps create a separate working copy because the runners append to logs and the analysis overwrites derived files.

```bash
set -e
echo '731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1  mnist.npz' | sha256sum -c -
python -m venv .venv
source .venv/bin/activate
python -m pip install -r benchmark/requirements.txt
mkdir -p runs
work=$(mktemp -d runs/run.XXXXXXXX)
cp -r benchmark/. "$work/"
cp mnist.npz "$work/"
cd "$work"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
rm QSVM_Matched_Revision/matched_hry_attempts.jsonl QSVM_Matched_ZZ_MNIST/matched_zz_attempts.jsonl QSVM_Runtime_Benchmark/runtime.jsonl
(cd QSVM_Matched_Revision && python run_matched_hry.py ../mnist.npz --components 2 && python run_matched_hry.py ../mnist.npz --components 4 && python summarize.py)
(cd QSVM_Matched_ZZ_MNIST && python run_matched_zz.py ../mnist.npz && python summarize.py)
core=$(python -c 'import os; print(min(os.sched_getaffinity(0)))')
(cd QSVM_Runtime_Benchmark && taskset -c "$core" python benchmark.py ../mnist.npz)
python results/analyze.py .
python tuned/check_tuned.py
```

Inspect the new JSONL status fields for errors before interpreting results. The analysis writes CSVs and PDF figures. The PNG previews in the root README depict the archived runs. Compare timing distributions on your machine separately. The small ComputeUncompute profile is excluded from the matched timing table.

Each runner imports the preprocessing function from its local 700_SVM_QSVM_Train_Only.py. Use the matched runners above for the reported experiments. The original OpenML and pooled Keras sample IDs are not interchangeable.

## Optional notebooks

[H+RY validation](QSVM_HRY_Validation_Colab.ipynb) uses small fixed inputs. [IBM ZZ hardware check](IBM_ZZ_Hardware_Check.ipynb) is independent of the simulator results. It uses a private Colab secret and may consume IBM account resources. Review the backend and job settings before executing. Keep credentials out of version control.


## Audited Figure 1

[View Figure 1](results/accuracy_by_size.png) · [Recorded checks](results/R1_verification.md) · [Archived 700-example figure](results/paired_accuracy.pdf)

Run from the repository root. The verification script uses the standard library. Plotting requires Matplotlib and pandas (tested with 3.10.8 and 2.2.3, respectively).

```bash
python benchmark/check_manuscript.py
python benchmark/plot_accuracy_by_size.py --output regenerated.png
```

The generator reads all 63 pairs from `results/paired_accuracy.csv` relative to this directory. Omitting `--output` replaces the tracked PNG. Font and rendering differences can change its checksum across environments. Use a separate output file when comparing installations.
