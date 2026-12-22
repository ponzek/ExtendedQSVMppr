"""Summarize completed paired Qiskit runs and audit agreement."""
import json
from pathlib import Path
from statistics import mean, stdev
from collections import Counter

rows = [json.loads(line) for line in Path("matched_hry_attempts.jsonl").read_text().splitlines()]
print(Counter(row["status"] for row in rows))
for batch in {row["batch"] for row in rows}:
    subset = [r for r in rows if r["batch"] == batch and r.get("accuracy") is not None]
    for size in (300, 500, 700):
        group = [r for r in subset if r["size"] == size]
        scores = {}
        for backend in ("RBF", "qiskit_states", "pennylane_states", "cirq_states"):
            for scale in (("",) if backend == "RBF" else ("1x", "pi")):
                selected = [r["accuracy"] for r in group if r["backend"] == backend and r.get("scale", "") == scale]
                if selected:
                    scores[backend + scale] = (len(selected), round(100 * mean(selected), 2))
        qiskit = {(r["seed"], r["scale"]): r["accuracy"] for r in group
                   if r["backend"] == "qiskit_states"}
        paired = [100 * (value - qiskit[seed, "pi"])
                  for (seed, scale), value in sorted(qiskit.items())
                  if scale == "1x" and (seed, "pi") in qiskit]
        if len(paired) > 1:
            print("Paired 1x minus pi, percentage points (mean, SD, n)",
                  round(mean(paired), 2), round(stdev(paired), 2), len(paired))
        print(size, rows[[r["batch"] for r in rows].index(batch)].get("components", 2), scores)
for key in {(r["batch"], r["size"], r["seed"], r["scale"]) for r in rows if "predictions" in r}:
    preds = [r["predictions"] for r in rows if "predictions" in r and (r["batch"],r["size"],r["seed"],r["scale"]) == key]
    if len(preds) == 3 and any(p != preds[0] for p in preds[1:]):
        print("Prediction mismatch", key)
print("Max error", max(r.get("max_kernel_error", 0) for r in rows))
