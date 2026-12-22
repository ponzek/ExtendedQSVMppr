"""Check coverage and split identity against the earlier matched H+RY run."""
import json
from pathlib import Path
from sys import argv

def load(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]

def split_records(rows):
    return {(row["size"], row["seed"]): (row["train_ids"], row["test_ids"])
            for row in rows if row["status"] == "split" and row.get("components", 2) == 2}

zz = load("matched_zz_attempts.jsonl")
hry = load(argv[1])
assert split_records(zz) == split_records(hry)
assert len(split_records(zz)) == 21
assert {row["dataset_sha256"] for row in zz if row["status"] == "setup"} == {
    row["dataset_sha256"] for row in hry if row["status"] == "setup"}
passed = {(row["size"], row["seed"], row["backend"], row["scale"])
          for row in zz if row["status"] == "pass" and "scale" in row}
expected = {(size, seed, backend, scale)
            for size in (300, 500, 700) for seed in range(42, 49)
            for backend in ("qiskit_states", "pennylane_states", "cirq_states")
            for scale in ("1x", "pi")}
assert passed == expected
print("Verified identical split IDs and dataset hash, plus all 126 quantum conditions.")
