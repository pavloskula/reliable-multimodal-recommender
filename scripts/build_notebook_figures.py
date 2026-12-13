"""Package the notebook's standalone aggregate figures."""

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def architecture_figure(out):
    fig, axis = plt.subplots(figsize=(11, 4))
    axis.set(xlim=(0, 10), ylim=(0, 5))
    axis.axis("off")
    nodes = {
        "MovieLens ratings\nand catalog": (1.3, 3.9), "TMDB posters\nand plots": (1.3, 1.1),
        "Temporal split": (3.4, 3.9), "Frozen ResNet18 · 512D\nTF-IDF + SVD · 128D": (3.4, 1.1),
        "Prefix graph +\nshared candidates": (5.6, 3.9), "Movie-ID alignment\n+ availability flags": (5.6, 1.1),
        "Ranking\nPopularity · kNN\nGraphSAGE": (7.5, 2.45), "Top 10 +\nshared metrics": (9.1, 2.45),
    }
    for i in (0, 2):
        for y in (nodes["MovieLens ratings\nand catalog"][1], nodes["TMDB posters\nand plots"][1]):
            axis.annotate("", (2.65 + i * 1.06, y), (2.05 + i * 1.06, y), arrowprops={"arrowstyle": "->", "color": "#475569"})
    for y in (1.1, 3.9):
        axis.annotate("", (7.0, 2.45), (6.28, y), arrowprops={"arrowstyle": "->", "color": "#475569"})
    axis.annotate("", (8.55, 2.45), (8.05, 2.45), arrowprops={"arrowstyle": "->", "color": "#475569"})
    for label, (x, y) in nodes.items():
        axis.text(x, y, label, ha="center", va="center", fontsize=11, color="#172554",
                  bbox={"boxstyle": "round,pad=0.5", "fc": "#eff6ff", "ec": "#6585a7"})
    fig.tight_layout()
    fig.savefig(out / "architecture.png", dpi=155, bbox_inches="tight")
    plt.close(fig)


def main():
    out = Path("docs/notebook_figures")
    out.mkdir(exist_ok=True)
    architecture_figure(out)
    ext = Path("outputs/extensions")
    figures = {"e2_ranking.png": ext / "e2/full/figures/window_metrics.png", "e6_cold.png": ext / "e6/cold_ranking.png"}
    for name in ("e3_ablation", "e4_sensitivity", "e5_ranking", "e5_training"):
        figures[f"{name}.png"] = ext / f"figures_e3_e5/{name}.png"
    for name, source in figures.items():
        shutil.copyfile(source, out / name)

    data = json.loads(Path("docs/notebook_evidence.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    ratings = data["data"]["ratings_by_value"]
    for split, counts in ratings.items():
        scores = sorted(counts, key=float)
        total = sum(counts.values())
        axes[0].plot([float(rating) for rating in scores], [counts[rating] / total for rating in scores], marker="o", label=split)
    axes[0].set(xlabel="Stars", ylabel="Fraction of split", title="MovieLens rating distribution", ylim=(0, None))
    axes[0].legend(frameon=False)
    audit = json.loads(Path("docs/results.json").read_text())["coverage"]
    for i, split in enumerate(("validation", "test")):
        counts = audit["heldout"][split]["events_by_train_overlap"]
        retained = counts["known_user_known_movie"]
        left = 0
        for value, label in ((retained, "Eligible"), (counts["known_user_new_movie"], "New item, known user"),
                             (counts["new_user_known_movie"] + counts["new_user_new_movie"], "New user")):
            axes[1].barh(i, value, left=left, label=label if i == 0 else None)
            left += value
    axes[1].set(xlabel="Ratings", yticks=(0, 1), yticklabels=("Validation", "Held-out"), title="Temporal eligibility")
    axes[1].legend(loc="center right", fontsize=8, facecolor="white", framealpha=1)
    fig.tight_layout()
    fig.savefig(out / "data_coverage.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for name, model in data["historical"]["training"].items():
        curve = model["loss_history"]
        epochs = [r["epoch"] for r in curve]
        axes[0].plot(epochs, [r["loss"] for r in curve], label=name)
        recalls = [r["primary_recall_at_10"] for r in curve]
        line, = axes[1].plot(epochs, recalls, label=name)
        best = model["best_epoch"]
        axes[1].scatter(best, recalls[best - 1], color=line.get_color(), s=20)
    axes[0].set(xlabel="Epoch", ylabel="Training BCE", title="Original training loss")
    axes[1].set(xlabel="Epoch", ylabel="Recall@10", title="Validation and selected epochs")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "original_graphsage.png", dpi=140)
    plt.close(fig)


    e7 = data["e7"]
    if e7.get("genre") and all("training_history" in arm for arm in e7["genre"].values()):
        fig, axis = plt.subplots(figsize=(6, 3.2))
        for arm, metrics in e7["genre"].items():
            trace = metrics["training_history"]
            axis.plot([r["epoch"] for r in trace], [r["loss"] for r in trace], marker="o", label=arm)
        axis.set(xlabel="Epoch", ylabel="Training BCE", title="E7 Colab genre training")
        axis.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out / "e7_genre_training.png", dpi=140)
        plt.close(fig)
    if "downstream" in e7:
        fig, axes = plt.subplots(2, 3, figsize=(10, 5))
        for column, (window, arms) in enumerate(e7["downstream_runs"].items()):
            for row, metric in enumerate(("recall_at_10", "ndcg_at_10")):
                ranked = next(r for r in e7["downstream"]["aggregate"]
                              if r["window"] == window and r["cohort"] == "primary" and r["metric"] == metric)
                axis = axes[row, column]
                axis.bar(("Frozen", "Layer4"), [ranked[arm + "_mean"] for arm in arms],
                         yerr=[ranked[arm + "_sample_sd"] for arm in arms], capsize=3, color=["#426a9f", "#ce7734"])
                axis.set_ylim(bottom=0)
                axis.set_title(window if row == 0 else "")
                if column == 0:
                    axis.set_ylabel("Recall@10" if row == 0 else "NDCG@10")
        fig.suptitle("E7 poster-only GraphSAGE · Three seed means and sample SD")
        fig.tight_layout()
        fig.savefig(out / "e7_poster_ranking.png", dpi=140)
        plt.close(fig)

        fig, axes = plt.subplots(1, 3, figsize=(9, 3.1), sharey=True)
        for axis, (window, arms) in zip(axes, e7["downstream_runs"].items()):
            for (arm, runs), color in zip(arms.items(), ("#426a9f", "#ce7734")):
                for i, run in enumerate(runs):
                    loss = run["loss_history"]
                    axis.plot([r["epoch"] for r in loss], [r["loss"] for r in loss],
                              color=color, alpha=0.6, label=arm if i == 0 else None)
            axis.set(title=window, xlabel="Epoch")
        axes[0].set_ylabel("Training BCE")
        axes[0].legend(frameon=False)
        fig.suptitle("E7 local GraphSAGE training traces")
        fig.tight_layout()
        fig.savefig(out / "e7_poster_training.png", dpi=140)
        plt.close(fig)


if __name__ == "__main__":
    main()
