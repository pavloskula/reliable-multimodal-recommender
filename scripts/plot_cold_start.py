"""Plot the saved E6 cold-catalog ranking summary."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    results = json.loads((args.run_dir / "summary.json").read_text())
    windows = results["windows"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    methods = (("uniform", "Uniform · 3 seeds", "#6e647f"), ("poster", "Poster centroid", "#356b9a"),
               ("plot", "Plot centroid", "#ad592d"), ("multimodal", "Equal-weight fusion", "#247c65"))
    for ax, metric, title in zip(axes, ("recall_at_10", "ndcg_at_10"), ("Primary Recall@10", "Primary NDCG@10")):
        for i, (method, label, color) in enumerate(methods):
            locations = [j + (i - 1.5) * 0.19 for j in range(len(windows))]
            if method == "uniform":
                rows = [r for r in results["uniform"] if r["cohort"] == "primary" and r["metric"] == metric]
                ax.bar(locations, [row["mean"] for row in rows], width=0.18, label=label, color=color)
                for x, row in zip(locations, rows):
                    low, high = max(0, row["mean"] - row["sample_sd"]), row["mean"] + row["sample_sd"]
                    ax.vlines(x, low, high, color="0.25", linewidth=0.8)
            else:
                ax.bar(locations, [w["metrics"][method]["primary"][metric] for w in windows], width=0.18,
                       label=label, color=color)
        ax.set(title=title, xticks=range(len(windows)), xticklabels=[w["window"] for w in windows], ylim=(0, None))
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", frameon=False, ncol=4, fontsize=9)
    fig.suptitle("E6 · Retrospective cold-catalog ranking")
    fig.tight_layout(rect=(0, 0.1, 1, 0.93))
    fig.savefig(args.run_dir / "cold_ranking.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
