# Springer QSVM follow-up analyses

Run `python results/analyze.py .` from the benchmark directory with mnist.npz and the unpacked experiment folders. This regenerates CSVs and figures in place. The original analysis used scikit-learn 1.8.0 and NumPy 2.3.5.

The paired accuracy differences and timing figures use the original logs. Accuracy uses the Qiskit reference and pairs scales by seed, size, and qubit count. The reported sample SD describes variation across splits. At 700 training examples, pairwise test-set overlap ranged from 1 to 16 of 300 examples. Runtime dots are the individual repeats and lines connect condition medians.

The kernel diagnostic rebuilds the two-qubit circuits with exact NumPy statevectors on the logged 700/300 splits. The resulting SVM predictions match all 8,400 logged Qiskit predictions for those conditions. For each split, the diagnostic reports mean test–train kernel similarity for same-class and different-class pairs, then takes their difference. The gap is descriptive and does not isolate periodic aliasing as a cause.

The exploratory sweep uses seven candidate scales (0.05, 0.1, 0.25, 0.5, 1, 2, and π) and five stratified folds inside each outer training split. StandardScaler and PCA are fitted inside each fold, and the default precomputed-kernel SVC is used throughout. Ties go to the smaller candidate. The selected candidate is refitted on the full training split and evaluated on the outer test split. These are previously analyzed outer splits. Treat the findings as exploratory. The best candidate was usually at the lower grid boundary, so the experiment does not establish an optimal scale.
