# Springer revision benchmark
The original archives and results are separate. This folder reuses the training-only preprocessing and statevector validation code. It uses the Keras MNIST distribution, pools its two source partitions, then recreates seeded stratified partitions. This is a fresh experiment, with no claim of identical sample IDs to the prior OpenML runs. Each seed uses the same selected rows for every framework, scale, and dimension. The training subset alone fits StandardScaler and PCA.

## Run
Supply a Keras-format MNIST NPZ. From this directory:
    python run_matched_hry.py /path/to/mnist.npz --components 2
    python run_matched_hry.py /path/to/mnist.npz --components 4
    python summarize.py

The JSONL file is append-only. Errors and kernel mismatches appear as distinct statuses. Classifier prediction differences can occur despite kernel agreement to numerical tolerance and are audited by the summary script. The two-component run predates the explicit components field, so the summary treats its missing value as 2.
