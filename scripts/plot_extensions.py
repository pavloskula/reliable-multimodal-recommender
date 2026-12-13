"""Plot saved E3–E5 results without fitting or scoring models."""

import argparse
import csv
import json
import platform
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path("outputs/extensions")
COLORS = ("#356b9a", "#ad592d", "#247c65", "#7d5699")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(figure, path):
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(path, dpi=180)
    plt.close(figure)


def loss_lines(ax, curves, label, color):
    points = [[row["loss"] for row in trace] for trace in curves]
    epochs = range(1, len(points[0]) + 1)
    for curve in points:
        ax.plot(epochs, curve, color=color, alpha=0.16)
    ax.plot(epochs, [statistics.mean(values) for values in zip(*points)], label=label, color=color)


def plot_ablation(output):
    root = ROOT / "e3"
    with (root / "paired_runs.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, metric, label in zip(axes, ("recall_at_10", "ndcg_at_10"), ("Recall@10", "NDCG@10")):
        same = [row for row in rows if row["cohort"] == "primary" and row["metric"] == metric]
        ax.scatter([int(row["seed"]) for row in same], [float(row["content_minus_control"]) for row in same], color=COLORS[0])
        ax.axhline(0, color="0.6", linewidth=1)
        ax.set_xticks(range(101, 106))
        ax.set_xlabel("Seed")
        ax.set_ylabel(f"Content − control {label}")
    data = [read(root / str(seed) / "paired_metrics.json")["models"] for seed in range(101, 106)]
    for i, (name, label) in enumerate((("random_plus_zeros", "Zeros"), ("random_plus_content", "Content"))):
        loss_lines(axes[2], [r[name]["epoch_history"] for r in data], label, COLORS[i])
    axes[2].set(xlabel="Epoch", ylabel="Training BCE")
    axes[2].legend(frameon=False)
    fig.suptitle("E3 · Matched ablation on validation")
    save(fig, output / "e3_ablation.png")


def plot_sensitivity(output):
    data = read(ROOT / "e4/summary.json")["curves"]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6))
    panels = (("recall_at_10", "Primary Recall@10"), ("ndcg_at_10", "Primary NDCG@10"),
              ("sparse_recall_at_10", "Sparse Recall@10"), ("overlap", "Top-10 overlap"))
    for ax, (metric, label) in zip(axes.flat, panels):
        for i, (mode, title) in enumerate((("posters", "Posters"), ("plots", "Plots"), ("both", "Both"))):
            same = [row for row in data if row["mode"] == mode]
            x = [row["percent"] for row in same]
            ax.fill_between(x, [row[f"{metric}_min"] for row in same], [row[f"{metric}_max"] for row in same], alpha=0.14, color=COLORS[i])
            ax.plot(x, [row[f"{metric}_mean"] for row in same], color=COLORS[i], marker="o", markersize=3, label=title)
        ax.set(title=label, xlabel="Eligible movies masked (%)", xticks=(0, 10, 25, 50, 75, 100))
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.2)
        if metric == "sparse_recall_at_10" and all(row[f"{metric}_mean"] == 0 for row in data):
            ax.set_yticks([0])
            ax.text(0.5, 0.5, "Zero hits at every fraction", ha="center", transform=ax.transAxes)
    axes[0, 0].legend(frameon=False, loc="lower left")
    fig.suptitle("E4 · Mean and observed seed range on validation")
    save(fig, output / "e4_sensitivity.png")


def plot_preference(output):
    root = ROOT / "e5_cpu"
    report = read(root / "summary.json")
    windows = list(report["windows"])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, metric, label in zip(axes, ("recall_at_10", "ndcg_at_10"), ("Primary Recall@10", "Primary NDCG@10")):
        same = [row for row in report["aggregate"] if row["cohort"] == "primary" and row["metric"] == metric]
        for i, (variant, name) in enumerate((("interaction", "Interaction"), ("preference", "Preference"))):
            ax.errorbar([j + (i - 0.5) * 0.15 for j in range(len(windows))], [r[f"{variant}_mean"] for r in same],
                        yerr=[r[f"{variant}_sample_sd"] for r in same], fmt="o", capsize=3, color=COLORS[i], label=name)
        for i, (variant, name) in enumerate((("ordinary_popularity", "Popularity"), ("high_rating_popularity", "High-rating popularity")), 2):
            ax.plot(range(len(windows)), [report["windows"][w][variant]["primary"][metric] for w in windows], linestyle=":",
                    marker="s", color=COLORS[i], label=name)
        ax.set(title=label, xticks=range(len(windows)), xticklabels=windows, ylim=(0, None))
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("E5 · Rolling performance, mean and sample SD")
    save(fig, output / "e5_ranking.png")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, window in zip(axes, windows):
        for i, variant in enumerate(("interaction", "preference")):
            curves = [read(root / window / f"{seed}_{variant}.json")["loss_history"] for seed in (42, 301, 302)]
            loss_lines(ax, curves, variant.title(), COLORS[i])
        ax.set(title=window, xlabel="Epoch")
    axes[0].set_ylabel("Objective value")
    axes[0].legend(frameon=False)
    fig.suptitle("E5 · Training traces for two different objectives")
    save(fig, output / "e5_training.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    plot_ablation(args.output_dir)
    plot_sensitivity(args.output_dir)
    plot_preference(args.output_dir)
    (args.output_dir / "renderer.json").write_text(json.dumps({"python": platform.python_version(),
        "matplotlib": matplotlib.__version__}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
