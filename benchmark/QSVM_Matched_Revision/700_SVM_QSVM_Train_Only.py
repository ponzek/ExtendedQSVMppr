#!/usr/bin/env python3
"""
============================================================================
QSVM 700 Samples — All Frameworks (PennyLane, Cirq, Qiskit)
============================================================================
MNIST binary classification (digits 0 vs 1)
PCA to 2 features → 2-qubit quantum kernel → SVM with precomputed kernel

700 train / 300 test, 7 runs per configuration
Configurations:
  A) Basic H+RY (NO ZZ entanglement)
  B) ZZFeatureMap (WITH ZZ entanglement, 2 reps)

Adapted from Colab notebooks for local execution on Apple M5.
Results saved incrementally to QSVM/results/
============================================================================
"""

import os
import sys
import time
import json
import warnings
import argparse
import numpy as np
import pandas as pd
from datetime import datetime
from scipy import stats
from tqdm import tqdm

# ML imports
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, roc_auc_score
)

warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================
N_TRAIN = 700
N_TEST = 300
N_RUNS = 7
N_QUBITS = 2
N_PCA = 2
ZZ_REPS = 2
BASE_SEED = 42
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results_train_only')


def setup():
    """Create results directory and print system info."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("=" * 70)
    print("⚛️  QSVM 700 — Local Execution (All Frameworks)")
    print("=" * 70)
    print(f"   Train: {N_TRAIN} | Test: {N_TEST} | Runs: {N_RUNS}")
    print(f"   PCA: {N_PCA}D → {N_QUBITS} qubits | ZZ reps: {ZZ_REPS}")
    print(f"   Results: {RESULTS_DIR}")
    print(f"   Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)


def load_mnist():
    """Load MNIST, filter to 0/1, and return raw features."""
    print("\n📦 Loading MNIST dataset...")
    mnist = fetch_openml('mnist_784', version=1, as_frame=False)
    X, y = mnist.data, mnist.target.astype(int)
    mask = (y == 0) | (y == 1)
    X, y = X[mask], y[mask]
    print(f"   Total 0/1 samples: {len(y)}")

    return X, y


def prepare_data(X, y, seed):
    """Split, PCA, and scale for a single run."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=seed, stratify=y
    )

    # Only the samples used to train the classifier may fit preprocessing.
    X_train_raw = X_train[:N_TRAIN]
    X_test_raw = X_test[:N_TEST]
    y_train_sub = y_train[:N_TRAIN]
    y_test_sub = y_test[:N_TEST]

    scaler = StandardScaler()
    X_train_standardized = scaler.fit_transform(X_train_raw)
    X_test_standardized = scaler.transform(X_test_raw)

    pca = PCA(n_components=N_PCA, random_state=seed)
    X_train_sub = pca.fit_transform(X_train_standardized)
    X_test_sub = pca.transform(X_test_standardized)

    # Scale for quantum circuits
    X_train_q = X_train_sub * np.pi
    X_test_q = X_test_sub * np.pi

    return X_train_sub, y_train_sub, X_test_sub, y_test_sub, X_train_q, X_test_q


def compute_metrics(y_true, y_pred, y_score, elapsed):
    """Compute all metrics (matching Colab output format)."""
    y_score_norm = (y_score - y_score.min()) / (y_score.max() - y_score.min() + 1e-10)
    return {
        'accuracy': accuracy_score(y_true, y_pred) * 100,
        'precision': precision_score(y_true, y_pred, average='binary'),
        'recall': recall_score(y_true, y_pred, average='binary'),
        'f1': f1_score(y_true, y_pred, average='binary'),
        'roc_auc': roc_auc_score(y_true, y_score_norm),
        'time': elapsed
    }


def print_run_result(result, run, label):
    """Print a single run's results."""
    print(f"   ✅ {label} Run {run}: "
          f"Acc={result['accuracy']:.1f}%, "
          f"F1={result['f1']:.3f}, "
          f"Time={result['time']:.1f}s")


def print_summary(df, label):
    """Print mean±std with 95% CI for a results DataFrame."""
    print(f"\n{'=' * 60}")
    print(f"📊 {label} — RESULTS SUMMARY")
    print(f"{'=' * 60}")
    print(f"\n{'Metric':<15} {'Mean':<10} {'Std':<10} {'95% CI':<20}")
    print("-" * 55)

    for metric in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'time']:
        values = df[metric].values
        mean_val = np.mean(values)
        std_val = np.std(values)

        if len(values) > 1:
            ci = stats.t.interval(0.95, len(values) - 1,
                                  loc=mean_val, scale=stats.sem(values))
            ci_str = f"[{ci[0]:.3f}, {ci[1]:.3f}]"
        else:
            ci_str = "N/A"

        if metric == 'accuracy':
            print(f"{metric.capitalize():<15} {mean_val:.1f}%    ±{std_val:.1f}%    {ci_str}")
        elif metric == 'time':
            print(f"{metric.capitalize():<15} {mean_val:.1f}s   ±{std_val:.1f}s   {ci_str}")
        else:
            print(f"{metric.capitalize():<15} {mean_val:.3f}    ±{std_val:.3f}    {ci_str}")


def save_results(results, prefix):
    """Save results to CSV with timestamp."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{prefix}_{timestamp}.csv"
    filepath = os.path.join(RESULTS_DIR, filename)
    df = pd.DataFrame(results)
    df.to_csv(filepath, index=False)
    print(f"💾 Saved: {filepath}")
    return df


def save_checkpoint(results, prefix, run):
    """Save incremental checkpoint after each run."""
    filepath = os.path.join(RESULTS_DIR, f"{prefix}_checkpoint.csv")
    df = pd.DataFrame(results)
    df.to_csv(filepath, index=False)
    return filepath


# ============================================================================
# PART 0: SVM BASELINE
# ============================================================================
def run_svm_baseline(X, y):
    """Classical SVM baseline with RBF kernel — 700 samples, 7 runs."""
    print("\n" + "=" * 70)
    print("🔹 PART 0: CLASSICAL SVM BASELINE (RBF kernel)")
    print(f"   {N_TRAIN} train / {N_TEST} test, {N_RUNS} runs")
    print("=" * 70)

    results = []
    for run in range(N_RUNS):
        seed = BASE_SEED + run
        print(f"\n🔷 Run {run + 1}/{N_RUNS} (seed={seed})")

        X_tr, y_tr, X_te, y_te, _, _ = prepare_data(X, y, seed)

        start = time.time()
        svm = SVC(kernel='rbf', C=1.0, probability=True)
        svm.fit(X_tr, y_tr)
        y_pred = svm.predict(X_te)
        y_score = svm.decision_function(X_te)
        elapsed = time.time() - start

        result = compute_metrics(y_te, y_pred, y_score, elapsed)
        result.update({'run': run + 1, 'framework': 'sklearn', 'circuit': 'Classical SVM (RBF)'})
        results.append(result)
        print_run_result(result, run + 1, "SVM")
        save_checkpoint(results, "svm_baseline_700", run + 1)

    df = save_results(results, "svm_baseline_700")
    print_summary(df, "CLASSICAL SVM BASELINE")
    return results


# ============================================================================
# PART 1-2: PENNYLANE
# ============================================================================
def run_pennylane(X, y, config='B'):
    """PennyLane QSVM — Config A (basic) or B (ZZFeatureMap)."""
    import pennylane as qml

    config_name = "ZZFeatureMap (WITH ZZ)" if config == 'B' else "Basic H+RY (NO ZZ)"
    prefix = f"pennylane_{'zz_WITHzz' if config == 'B' else 'basic_NOzz'}_700"

    print("\n" + "=" * 70)
    print(f"🟢 PENNYLANE — Config {'B' if config == 'B' else 'A'}: {config_name}")
    print(f"   {N_TRAIN} train / {N_TEST} test, {N_RUNS} runs")
    print("=" * 70)

    dev = qml.device("default.qubit", wires=N_QUBITS)

    if config == 'B':
        @qml.qnode(dev)
        def get_state(x):
            """ZZFeatureMap with 2 repetitions"""
            for i in range(N_QUBITS):
                qml.Hadamard(wires=i)
            for _ in range(ZZ_REPS):
                for i in range(N_QUBITS):
                    qml.RZ(x[i], wires=i)
                qml.CZ(wires=[0, 1])
                for i in range(N_QUBITS):
                    qml.RZ(x[i], wires=i)
            return qml.state()
    else:
        @qml.qnode(dev)
        def get_state(x):
            """Basic H+RY encoding only"""
            for i in range(N_QUBITS):
                qml.Hadamard(wires=i)
            for i in range(N_QUBITS):
                qml.RY(x[i], wires=i)
            return qml.state()

    results = []
    for run in range(N_RUNS):
        seed = BASE_SEED + run
        print(f"\n🔷 Run {run + 1}/{N_RUNS} (seed={seed})")

        _, y_tr, _, y_te, X_tr_q, X_te_q = prepare_data(X, y, seed)
        print(f"   Train: {len(y_tr)} samples, Test: {len(y_te)} samples")

        start = time.time()

        # Pre-compute quantum states
        print("   Pre-computing quantum states...")
        states_train = np.array([get_state(x) for x in tqdm(X_tr_q, desc="   Train states", leave=False)])
        states_test = np.array([get_state(x) for x in tqdm(X_te_q, desc="   Test states", leave=False)])

        # Vectorized kernel computation
        print("   Computing kernel matrices (vectorized)...")

        # K_train[i,j] = |<state_i|state_j>|^2
        inner = np.abs(states_train.conj() @ states_train.T) ** 2
        K_train = np.real(inner)

        # K_test[i,j] = |<test_i|train_j>|^2
        inner_test = np.abs(states_test.conj() @ states_train.T) ** 2
        K_test = np.real(inner_test)

        # Train QSVM
        qsvm = SVC(kernel='precomputed', probability=True)
        qsvm.fit(K_train, y_tr)
        y_pred = qsvm.predict(K_test)
        y_score = qsvm.decision_function(K_test)
        elapsed = time.time() - start

        result = compute_metrics(y_te, y_pred, y_score, elapsed)
        result.update({'run': run + 1, 'framework': 'PennyLane', 'circuit': config_name})
        results.append(result)
        print_run_result(result, run + 1, f"PL-{config}")
        save_checkpoint(results, prefix, run + 1)

    df = save_results(results, prefix)
    print_summary(df, f"PENNYLANE — {config_name}")
    return results


# ============================================================================
# PART 3-4: CIRQ
# ============================================================================
def run_cirq(X, y, config='B'):
    """Cirq QSVM — Config A (basic) or B (ZZFeatureMap)."""
    import cirq

    config_name = "ZZFeatureMap (WITH ZZ)" if config == 'B' else "Basic H+RY (NO ZZ)"
    prefix = f"cirq_{'zz_WITHzz' if config == 'B' else 'basic_NOzz'}_700"

    print("\n" + "=" * 70)
    print(f"🔵 CIRQ — Config {'B' if config == 'B' else 'A'}: {config_name}")
    print(f"   {N_TRAIN} train / {N_TEST} test, {N_RUNS} runs")
    print("=" * 70)

    qubits = [cirq.GridQubit(0, i) for i in range(N_QUBITS)]
    simulator = cirq.Simulator()

    def create_circuit(x, config_type):
        circuit = cirq.Circuit()
        for qubit in qubits:
            circuit.append(cirq.H(qubit))

        if config_type == 'B':
            for _ in range(ZZ_REPS):
                for i, qubit in enumerate(qubits):
                    circuit.append(cirq.rz(x[i])(qubit))
                for i in range(len(qubits) - 1):
                    circuit.append(cirq.CZ(qubits[i], qubits[i + 1]))
                for i, qubit in enumerate(qubits):
                    circuit.append(cirq.rz(x[i])(qubit))
        else:
            for i, qubit in enumerate(qubits):
                circuit.append(cirq.ry(x[i])(qubit))

        return circuit

    def get_statevector(x, config_type):
        circuit = create_circuit(x, config_type)
        result = simulator.simulate(circuit)
        return result.final_state_vector

    results = []
    for run in range(N_RUNS):
        seed = BASE_SEED + run
        print(f"\n🔷 Run {run + 1}/{N_RUNS} (seed={seed})")

        _, y_tr, _, y_te, X_tr_q, X_te_q = prepare_data(X, y, seed)
        print(f"   Train: {len(y_tr)} samples, Test: {len(y_te)} samples")

        start = time.time()

        # Pre-compute quantum states
        print("   Pre-computing quantum states...")
        states_train = np.array([
            get_statevector(x, config) for x in tqdm(X_tr_q, desc="   Train states", leave=False)
        ])
        states_test = np.array([
            get_statevector(x, config) for x in tqdm(X_te_q, desc="   Test states", leave=False)
        ])

        # Vectorized kernel computation
        print("   Computing kernel matrices (vectorized)...")
        K_train = np.real(np.abs(states_train.conj() @ states_train.T) ** 2)
        K_test = np.real(np.abs(states_test.conj() @ states_train.T) ** 2)

        # Train QSVM
        qsvm = SVC(kernel='precomputed', probability=True)
        qsvm.fit(K_train, y_tr)
        y_pred = qsvm.predict(K_test)
        y_score = qsvm.decision_function(K_test)
        elapsed = time.time() - start

        result = compute_metrics(y_te, y_pred, y_score, elapsed)
        result.update({'run': run + 1, 'framework': 'Cirq', 'circuit': config_name})
        results.append(result)
        print_run_result(result, run + 1, f"Cirq-{config}")
        save_checkpoint(results, prefix, run + 1)

    df = save_results(results, prefix)
    print_summary(df, f"CIRQ — {config_name}")
    return results


# ============================================================================
# PART 5-6: QISKIT (using ComputeUncompute — matches Colab methodology)
# ============================================================================
def run_qiskit(X, y, config='B'):
    """Qiskit QSVM — Config A (basic) or B (ZZFeatureMap).
    Uses ComputeUncompute + StatevectorSampler to match Colab methodology.
    """
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    from qiskit.circuit.library import ZZFeatureMap
    from qiskit.primitives import StatevectorSampler
    from qiskit_machine_learning.state_fidelities import ComputeUncompute
    from qiskit_machine_learning.kernels import FidelityQuantumKernel

    config_name = "ZZFeatureMap (WITH ZZ)" if config == 'B' else "Basic H+RY (NO ZZ)"
    prefix = f"qiskit_{'zz_WITHzz' if config == 'B' else 'basic_NOzz'}_700_simulator"

    print("\n" + "=" * 70)
    print(f"🟠 QISKIT — Config {'B' if config == 'B' else 'A'}: {config_name}")
    print(f"   {N_TRAIN} train / {N_TEST} test, {N_RUNS} runs")
    print(f"   Backend: StatevectorSampler (local simulator)")
    print("=" * 70)

    results = []
    for run in range(N_RUNS):
        seed = BASE_SEED + run
        print(f"\n{'=' * 50}")
        print(f"🔷 Run {run + 1}/{N_RUNS} (seed={seed})")
        print(f"{'=' * 50}")

        X_tr, y_tr, X_te, y_te, _, _ = prepare_data(X, y, seed)
        print(f"   Train: {len(y_tr)} samples, Test: {len(y_te)} samples")

        # Build feature map
        if config == 'B':
            feature_map = ZZFeatureMap(feature_dimension=N_PCA, reps=ZZ_REPS)
        else:
            params = ParameterVector('x', length=N_PCA)
            feature_map = QuantumCircuit(N_QUBITS)
            feature_map.h(0)
            feature_map.h(1)
            feature_map.ry(params[0], 0)
            feature_map.ry(params[1], 1)

        # Setup kernel (ComputeUncompute — matches Colab)
        sampler = StatevectorSampler()
        fidelity = ComputeUncompute(sampler=sampler)
        kernel = FidelityQuantumKernel(feature_map=feature_map, fidelity=fidelity)

        start = time.time()

        # Compute kernel matrices
        print("   Computing kernel matrices (ComputeUncompute)...")
        print("   ⚠️  This is the slowest step — Qiskit evaluates circuits pair-by-pair")
        try:
            K_train = kernel.evaluate(X_tr)
            print(f"   K_train computed: {K_train.shape}")
            K_test = kernel.evaluate(X_te, X_tr)
            print(f"   K_test computed: {K_test.shape}")
        except Exception as e:
            print(f"   ❌ Kernel computation failed: {e}")
            print("   Skipping this run...")
            continue

        # Train QSVM
        qsvm = SVC(kernel='precomputed', probability=True)
        qsvm.fit(K_train, y_tr)
        y_pred = qsvm.predict(K_test)
        y_score = qsvm.decision_function(K_test)
        elapsed = time.time() - start

        result = compute_metrics(y_te, y_pred, y_score, elapsed)
        result.update({
            'run': run + 1,
            'framework': 'Qiskit',
            'circuit': config_name,
            'hardware': False
        })
        results.append(result)

        print(f"\n   ✅ Run {run + 1} RESULTS:")
        print(f"      Accuracy:  {result['accuracy']:.1f}%")
        print(f"      F1-Score:  {result['f1']:.3f}")
        print(f"      ROC-AUC:   {result['roc_auc']:.3f}")
        print(f"      Time:      {elapsed:.1f}s")
        save_checkpoint(results, prefix, run + 1)

    if results:
        df = save_results(results, prefix)
        print_summary(df, f"QISKIT — {config_name}")
    else:
        print("❌ No successful Qiskit runs completed.")
    return results


# ============================================================================
# COMBINED RESULTS
# ============================================================================
def print_combined_summary(all_results):
    """Print and save combined results across all frameworks."""
    print("\n" + "=" * 70)
    print("📊 COMBINED RESULTS — ALL FRAMEWORKS (700 samples)")
    print("=" * 70)

    df = pd.DataFrame(all_results)

    # Group by framework + circuit
    groups = df.groupby(['framework', 'circuit'])
    for (fw, circ), group in groups:
        print(f"\n  {fw} — {circ}:")
        for metric in ['accuracy', 'f1', 'roc_auc', 'time']:
            values = group[metric].values
            mean_val = np.mean(values)
            std_val = np.std(values)
            if metric == 'accuracy':
                print(f"    {metric.capitalize():<12} {mean_val:.1f}% ± {std_val:.1f}%")
            elif metric == 'time':
                print(f"    {metric.capitalize():<12} {mean_val:.1f}s ± {std_val:.1f}s")
            else:
                print(f"    {metric.capitalize():<12} {mean_val:.3f} ± {std_val:.3f}")

    # Save combined
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = os.path.join(RESULTS_DIR, f"combined_700_results_{timestamp}.csv")
    df.to_csv(filepath, index=False)
    print(f"\n💾 Combined results: {filepath}")

    # Save environment info
    env_info = {
        'timestamp': timestamp,
        'python': sys.version,
        'n_train': N_TRAIN,
        'n_test': N_TEST,
        'n_runs': N_RUNS,
        'n_qubits': N_QUBITS,
        'pca_components': N_PCA,
        'zz_reps': ZZ_REPS,
        'base_seed': BASE_SEED,
    }
    try:
        import qiskit
        env_info['qiskit'] = qiskit.__version__
        import pennylane
        env_info['pennylane'] = pennylane.__version__
        import cirq
        env_info['cirq'] = cirq.__version__
        env_info['numpy'] = np.__version__
    except:
        pass

    env_path = os.path.join(RESULTS_DIR, f"environment_{timestamp}.json")
    with open(env_path, 'w') as f:
        json.dump(env_info, f, indent=2)
    print(f"💾 Environment info: {env_path}")


# ============================================================================
# MAIN
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description='QSVM 700 — All Frameworks')
    parser.add_argument('--part', type=str, default='all',
                        choices=['all', 'svm', 'pennylane', 'cirq', 'qiskit',
                                 'pl-a', 'pl-b', 'cirq-a', 'cirq-b',
                                 'qiskit-a', 'qiskit-b', 'fast'],
                        help='Which part to run (default: all)')
    parser.add_argument('--quick', action='store_true',
                        help='Quick sanity check: 50 samples, 1 run')
    args = parser.parse_args()

    # Quick mode overrides
    if args.quick:
        global N_TRAIN, N_TEST, N_RUNS
        N_TRAIN = 50
        N_TEST = 25
        N_RUNS = 1
        print("⚡ QUICK MODE: 50 train / 25 test / 1 run")

    setup()
    X, y = load_mnist()
    all_results = []

    # Determine what to run
    part = args.part

    # SVM Baseline
    if part in ('all', 'svm', 'fast'):
        results = run_svm_baseline(X, y)
        all_results.extend(results)

    # PennyLane Config A
    if part in ('all', 'pennylane', 'pl-a', 'fast'):
        results = run_pennylane(X, y, config='A')
        all_results.extend(results)

    # PennyLane Config B
    if part in ('all', 'pennylane', 'pl-b', 'fast'):
        results = run_pennylane(X, y, config='B')
        all_results.extend(results)

    # Cirq Config A
    if part in ('all', 'cirq', 'cirq-a', 'fast'):
        results = run_cirq(X, y, config='A')
        all_results.extend(results)

    # Cirq Config B
    if part in ('all', 'cirq', 'cirq-b', 'fast'):
        results = run_cirq(X, y, config='B')
        all_results.extend(results)

    # Qiskit Config A
    if part in ('all', 'qiskit', 'qiskit-a'):
        results = run_qiskit(X, y, config='A')
        all_results.extend(results)

    # Qiskit Config B
    if part in ('all', 'qiskit', 'qiskit-b'):
        results = run_qiskit(X, y, config='B')
        all_results.extend(results)

    # Combined summary
    if all_results:
        print_combined_summary(all_results)

    total_time = sum(r.get('time', 0) for r in all_results)
    print(f"\n{'=' * 70}")
    print(f"✅ ALL DONE! Total compute time: {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"   Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'=' * 70}")


if __name__ == '__main__':
    main()
