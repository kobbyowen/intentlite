"""Accuracy vs single-query latency, bubble area proportional to model size."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"tfidf-logreg": "tab:gray", "minilm": "tab:blue", "distilbert": "tab:orange"}
MARKERS = {"sklearn": "D", "pytorch-fp32": "o", "onnx-fp32": "s", "onnx-int8": "^"}

if __name__ == "__main__":
    rows = json.loads(Path("results/benchmark.json").read_text())["rows"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for r in rows:
        size = f", {r['size_mb']:.0f} MB" if r["size_mb"] else ""
        ax.scatter(
            r["p50_ms"], r["accuracy"] * 100,
            s=40 + 2 * (r["size_mb"] or 0), c=COLORS[r["model"]], marker=MARKERS[r["variant"]],
            alpha=0.8, edgecolors="black", linewidths=0.5,
            label=f"{r['model']} · {r['variant']}{size}",
        )  # fmt: skip
    legend = ax.legend(fontsize=7.5, loc="lower right", markerscale=0.6, labelspacing=1.0)
    for handle in legend.legend_handles:
        handle.set_sizes([40])
    ax.set_xscale("log")
    ax.set_xlabel("p50 latency per query, ms (CPU, 4 threads, log scale)")
    ax.set_ylabel("Banking77 test accuracy (%)")
    ax.set_title("Accuracy / latency / size trade-off")
    ax.grid(alpha=0.3, which="both")
    ax.set_xlim(0.3, 20)
    fig.tight_layout()
    fig.savefig("results/accuracy_vs_latency.png", dpi=150)
