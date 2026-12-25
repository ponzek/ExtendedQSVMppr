"""Regenerate audited R1 Figure 1 from the 63 archived Qiskit pairs."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"
PANELS = [("H+RY", 2), ("H+RY", 4), ("ZZ", 2)]
SIZES = (300, 500, 700)


def plot(output):
    data = pd.read_csv(RESULTS / "paired_accuracy.csv")
    expected = {(m, q, n, seed) for m, q in PANELS for n in SIZES for seed in range(42, 49)}
    keys = data[["map", "qubits", "size", "seed"]]
    if len(data) != len(expected) or set(keys.itertuples(index=False, name=None)) != expected:
        raise ValueError("Expected one row per map, qubit count, training size and seed.")
    scores = data[["accuracy_1x", "accuracy_pi"]]
    if not ((scores >= 35) & (scores <= 100)).all().all():
        raise ValueError("Missing accuracy or value outside the figure's axis range.")
    fig, axes = plt.subplots(1, 3, figsize=(10, 4), sharey=True)
    for ax, (name, qubits) in zip(axes, PANELS):
        for j, size in enumerate(SIZES):
            mask = (data["map"] == name) & (data.qubits == qubits) & (data["size"] == size)
            values = scores.loc[mask].to_numpy()
            x = [j - .23, j + .23]
            ax.plot(x, values.T, color="#8996a6", lw=1, alpha=.8)
            means = values.mean(axis=0)
            ax.plot(x, means, color="#172d45", lw=2)
            for i, color in enumerate(["#006c7c", "#b44013"]):
                ax.scatter(x[i], means[i], color=color, marker=["o", "s"][i], s=42,
                           zorder=4, label=["Scale 1", "Scale π"][i] if not j else None)
        ax.set(xticks=range(3), xticklabels=SIZES, ylim=(35, 100), xlim=(-.45, 2.45),
               title=f"{name}, {qubits} qubits")
        ax.grid(axis="y", alpha=.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Test accuracy (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    fig.supxlabel("Training examples", y=.02)
    fig.tight_layout(rect=[0, .05, 1, .91])
    fig.savefig(output, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS / "accuracy_by_size.png")
    plot(parser.parse_args().output)
