"""Compare archived QSVM results with values transcribed from QSVM_R1_Audited.pdf."""
import csv
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / name).open(encoding="utf-8") as stream:
        if name.endswith(".jsonl"):
            return [json.loads(line) for line in stream]
        return list(csv.DictReader(stream))


def check(label, actual, expected):
    if actual != expected:
        raise ValueError(f"{label}: got {actual}, expected {expected}")
    print(f"{label}: {actual}")


def main():
    subprocess.run([sys.executable, str(ROOT / "verify_results.py")], check=True)
    pairs = read("results/paired_accuracy.csv")
    for name, q, drops, summary in [
        ("H+RY", 2, [20.29, 17.89, 17.29], [72.52, 55.24, 2.98, 14, 22.67]),
        ("H+RY", 4, [26.38, 24.91, 22.95], [79.71, 56.76, 5.81, 16.33, 32.33]),
        ("ZZ", 2, [3.24, 5.66, 2.95], [54.19, 51.24, 2.73, 0.33, 8]),
    ]:
        label = f"{name} {q}q"
        for size, expected in zip([300, 500, 700], drops):
            rows = [r for r in pairs if (r["map"], int(r["qubits"]), int(r["size"])) == (name, q, size)]
            d = [float(r["drop_pp"]) for r in rows]
            check(f"{label} {size} drop (pp)", round(mean(d), 2), expected)
        values = [mean(float(r[k]) for r in rows) for k in ("accuracy_1x", "accuracy_pi")]
        values.extend([stdev(d), min(d), max(d)])
        check(label + " 700 means, SD, min, max", [round(v, 2) for v in values], summary)

    timings = read("results/timing_summary.csv")
    for name, expected in [("H+RY", [0.1853, 0.6170, 0.5971]), ("ZZ", [0.3704, 1.4907, 1.0789])]:
        times = {r["backend"]: round(float(r["median"]), 4) for r in timings
                 if r["map"] == name and r["size"] == "700"}
        check(name + " Qiskit/PennyLane/Cirq (s)", [times[k] for k in ("Qiskit", "PennyLane", "Cirq")], expected)

    hry = read("QSVM_Matched_Revision/matched_hry_attempts.jsonl")
    zz = read("QSVM_Matched_ZZ_MNIST/matched_zz_attempts.jsonl")
    for name, data, count, limit in [("H+RY", hry, 252, "1.46e-14"), ("ZZ", zz, 126, "1.70e-12")]:
        runs = [r for r in data if r["status"] == "pass" and "max_kernel_error" in r]
        check(name + " count", len(runs), count)
        check(name + " maximum error", format(max(r["max_kernel_error"] for r in runs), ".2e"), limit)
        preds = {(r.get("components", 2), r["size"], r["seed"], r["scale"], r["backend"]): r["predictions"] for r in runs}
        differences = []
        for (q, n, seed, scale, backend), labels in preds.items():
            ref = preds[q, n, seed, scale, "qiskit_states"]
            if labels != ref:
                differences.append((q, n, seed, scale, backend, sum(a != b for a, b in zip(labels, ref))))
        check(name + " prediction differences", sorted(differences),
              [(2, 300, 44, "pi", "cirq_states", 1), (2, 500, 47, "1x", "cirq_states", 1)] if name == "H+RY" else [])
    baseline = [r["accuracy"] for r in hry if r.get("backend") == "RBF" and r["size"] == 700 and r.get("components", 2) == 2]
    check("RBF errors", sum(round(300 * (1 - a)) for a in baseline), 12)

    gaps = read("results/kernel_diagnostic.csv")
    for name, digits, expected in [("H+RY", 4, [0.0724, 0.0043]), ("ZZ", 5, [0.00266, 0.00036])]:
        check(name + " class gaps", [round(mean(float(r["gap"]) for r in gaps if r["map"] == name and r["scale"] == s), digits)
                                     for s in ("1x", "pi")], expected)
    selected = read("results/selected_scales.csv")
    folds = read("results/scale_validation.csv")
    check("Selected scales", len(selected), 14)
    for r in selected:
        groups = {}
        for f in folds:
            if (f["map"], f["seed"]) == (r["map"], r["seed"]):
                groups.setdefault(float(f["scale"]), []).append(float(f["validation_accuracy"]))
        best = min(groups, key=lambda s: (-round(mean(groups[s]), 12), s))
        expected = 0.10 if (r["map"], r["seed"]) == ("H+RY", "43") else 0.05
        check(f'{r["map"]} seed {r["seed"]} scale', (best, float(r["scale"])), (expected, expected))
    tuned = read("tuned/tuned_framework_results.csv")
    for name, expected in [("H+RY", 99.48), ("ZZ", 97.05)]:
        for framework in ("Qiskit", "PennyLane", "Cirq"):
            scores = [float(r["accuracy"]) for r in tuned if r["map"] == name and r["framework"] == framework]
            check(name + " " + framework + " splits and accuracy", (len(scores), round(100 * mean(scores), 2)), (7, expected))
            if name == "H+RY":
                check(framework + " tuned errors", sum(round(300 * (1-a)) for a in scores), 11)
    check("Tuned disagreements", sum(int(r["prediction_differences_vs_qiskit"]) for r in tuned), 0)
    for key, expected in [("train_kernel_error", "4.66e-15"), ("test_kernel_error", "4.88e-15")]:
        check(key, format(max(float(r[key]) for r in tuned), ".2e"), expected)
    runtime = read("QSVM_Runtime_Benchmark/runtime.jsonl")
    profile = next(r for r in runtime if r.get("backend") == "ComputeUncompute" and r["status"] == "pass")
    check("Profile train/test/shots/elapsed", (profile["size"], profile["test_size"], profile["shots"], round(profile["elapsed"], 2)), (24, 12, 1024, 2.82))
    trace = (ROOT / "QSVM_Runtime_Benchmark/compute_uncompute_profile.txt").read_text()
    check("Sampler calls", re.findall(r"^\s*(\d+) .*statevector_sampler.*_run_pub", trace, re.M), ["564"])
    for routine, seconds in [("_run_pub", 1.767), ("_preprocess_circuit", 0.427), ("get_counts", 0.867)]:
        values = [float(line.split()[3]) for line in trace.splitlines()
                  if line.rstrip().endswith(f"({routine})")]
        check(f"{routine} cumulative seconds", values, [seconds])
    figure = ROOT / "results" / "accuracy_by_size.png"
    check("Audited Figure 1 SHA-256", hashlib.sha256(figure.read_bytes()).hexdigest(),
          "7aa5bf3a7a621c87d7924c446d749b1e5a4993efd1fa24fc62748e60722034b8")
    print("PASS: checked audited R1 values and Figure 1 agree with the archive.")


if __name__ == "__main__":
    main()
