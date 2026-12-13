"""Plot the saved E2 window metrics and loss traces without model inference."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


LABELS = {"popularity": "Popularity", "item_item_knn": "Item–item kNN",
          "random": "Random GraphSAGE", "multimodal": "Multimodal GraphSAGE"}
COLORS = {"popularity": "#356b9a", "item_item_knn": "#7d5699",
          "random": "#ad592d", "multimodal": "#247c65"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads((args.run_dir / "summary.json").read_text(encoding="utf-8"))
    windows = report["windows"]
    plots = args.run_dir / "figures"
    plots.mkdir(exist_ok=False)
    panels = (("primary", "recall_at_10", "Primary Recall@10"), ("primary", "ndcg_at_10", "Primary NDCG@10"),
              ("sparse", "recall_at_10", "Sparse Recall@10"))

    figure, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    for ax, (slice_name, metric, title) in zip(axes, panels):
        series = {name: [window["models"][name]["metrics"][slice_name][metric] for window in windows.values()]
                  for name in LABELS}
        for i, (name, label) in enumerate(LABELS.items()):
            ax.bar([j + (i - 1.5) * 0.19 for j in range(len(windows))], series[name],
                   width=0.18, label=label, color=COLORS[name])
        ax.set_title(title)
        ax.set_xticks(range(len(windows)), list(windows))
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.25)
        ax.set_ylim(bottom=0)
        if all(value == 0 for values in series.values() for value in values):
            ax.set_yticks([0])
            ax.text(0.5, 0.5, "Zero hits across all windows", transform=ax.transAxes, ha="center", va="center")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    figure.suptitle("Exploratory rolling evaluation")
    figure.tight_layout(rect=(0, 0.09, 1, 0.91))
    figure.savefig(plots / "window_metrics.png", dpi=180)
    plt.close(figure)

    figure, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    for ax, (name, window) in zip(axes, windows.items()):
        for variant in ("random", "multimodal"):
            curve = window["models"][variant]["loss_history"]
            ax.plot([row["epoch"] for row in curve], [row["loss"] for row in curve],
                    label=LABELS[variant], color=COLORS[variant])
        ax.set_title(name)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Training BCE")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    figure.suptitle("GraphSAGE training loss by window")
    figure.tight_layout(rect=(0, 0.09, 1, 0.91))
    figure.savefig(plots / "training_loss.png", dpi=180)
    plt.close(figure)
    print(f"Saved both E2 figures to {plots} with Matplotlib {matplotlib.__version__}")


if __name__ == "__main__":
    main()
