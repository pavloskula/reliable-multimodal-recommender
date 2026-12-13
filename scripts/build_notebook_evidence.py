"""Collect non-sensitive notebook tables and real training traces from saved runs."""

import argparse
import csv
import math
import json
from collections import Counter
from pathlib import Path

from content_data import sha256, write_json
from rank_validation import read_ratings


def poster_comparison(root, read, paths):
    downstream = root / "poster_downstream"
    if not (downstream / "summary.json").is_file():
        return {"status": "pending verified Colab export"}
    configs, genre, traces = {}, {}, {}
    archive = root / "e7_downstream_inputs.zip"
    paths[str(archive)] = sha256(archive)
    for arm in ("frozen", "layer4"):
        folder = root / "import" / arm
        config = read(folder / "config.json")
        metrics = read(folder / "validation_metrics.json")
        if metrics["feature_sha256"] != sha256(folder / "features.npz"):
            raise ValueError(f"{arm} feature export changed")
        configs[arm] = {k: config[k] for k in ("epochs", "trainable_parameters", "runtime")}
        genre[arm] = {k: metrics[k] for k in ("macro_f1", "micro_f1", "threshold", "train_movies",
                      "validation_movies", "validation_label_assignments", "training_seconds",
                      "validation_and_export_seconds", "features", "per_genre", "feature_sha256",
                      "checkpoint_sha256")}
        history = folder / "training_history.csv"
        if history.is_file():
            paths[str(history)] = sha256(history)
            with history.open(newline="", encoding="utf-8") as source:
                trace = [{"epoch": int(r["epoch"]), "loss": float(r["loss"]), "seconds": float(r["seconds"])}
                         for r in csv.DictReader(source)]
            if ([r["epoch"] for r in trace] != list(range(1, config["epochs"] + 1))
                    or not math.isclose(sum(r["seconds"] for r in trace), metrics["training_seconds"])):
                raise ValueError(f"{arm} history disagrees with the verified export")
            genre[arm]["training_history"] = trace
        genre[arm]["failure_example"] = {
            k: v for k, v in metrics["failure_example"].items() if k in {"title", "expected", "predicted"}
        }
    summary = read(downstream / "summary.json")
    config = read(downstream / "config.json")
    for row in summary["aggregate"]:
        window = row["window"]
        if window in traces:
            continue
        arms = {"frozen": [], "layer4": []}
        for seed in config["seeds"]:
            for arm, runs in arms.items():
                scores = read(downstream / window / f"{seed}_{arm}.json")
                runs.append({k: scores[k] for k in ("seed", "parameters", "training_seconds", "loss_history")})
        traces[window] = arms
    return {"status": "verified encoder exports and poster-only ranking", "encoder_configs": configs,
            "genre": genre, "downstream": summary, "downstream_runs": traces, "seeds": config["seeds"],
            "archive_sha256": paths[str(archive)],
            "downstream_runtime": config["runtime"]}


def build():
    paths = {}

    def read(path):
        path = Path(path)
        paths[str(path)] = sha256(path)
        return json.loads(path.read_text(encoding="utf-8"))

    out = Path("outputs")
    ext = out / "extensions"
    data = read(out / "latest-small/summary.json")
    audit = read(out / "content/audit/audit.json")
    rating_histogram = {}
    for split in ("train", "validation", "test"):
        name = out / "latest-small" / f"{split}.csv"
        paths[str(name)] = sha256(name)
        rating_histogram[split] = dict(sorted(Counter(rating for _, _, rating, _ in read_ratings(name)).items()))
    original = read(out / "graphsage/validation/validation_metrics.json")["models"]
    frozen = read(out / "graphsage/test/frozen_run.json")
    predictions = read(out / "graphsage/test/ranking_examples.json")["local_inference"]
    e1 = read(ext / "e1/coverage.json")
    e2 = read(ext / "e2/full/summary.json")
    e3 = read(ext / "e3/summary.json")
    e4 = read(ext / "e4/summary.json")
    e5 = read(ext / "e5_cpu/summary.json")
    e6 = read(ext / "e6/summary.json")
    e9 = read(ext / "e9/summary.json")
    e9_config = read(ext / "e9/config.json")

    for row in e6["windows"]:
        row["expected_uniform_recall_at_10"] = 10 / row["cold_catalog"]
    e3["pairs"] = {}
    for seed in e3["seeds"]:
        models = read(ext / f"e3/{seed}/paired_metrics.json")["models"]
        e3["pairs"][str(seed)] = {name: {"loss": [r["loss"] for r in model["epoch_history"]],
                                      "primary": model["metrics"]["primary"], "selected_epoch": model["best_epoch"]}
                                  for name, model in models.items()}
    e5["loss_curves"] = {}
    for window in e5["windows"]:
        e5["loss_curves"][window] = {}
        for seed in (42, 301, 302):
            for name in ("interaction", "preference"):
                result = read(ext / "e5_cpu" / window / f"{seed}_{name}.json")
                e5["loss_curves"][window][f"{name} · {seed}"] = [row["loss"] for row in result["loss_history"]]
    return {
        "label": "Non-sensitive aggregate evidence from saved runs",
        "data": {"manifest": data["manifest"], "splits": data["splits"], "ratings_by_value": rating_histogram,
                 "genre_audit": {k: audit[k] for k in ("encoder_source_movies", "split_counts", "exclusion_reasons",
                                                       "genres", "genre_support")} },
        "historical": {"checkpoints": frozen["checkpoints"], "frozen_at_utc": frozen["frozen_at_utc"],
                       "frozen_inputs": {name: frozen["files"][name] for name in frozen["files"]
                                         if name.startswith("checkpoint_") or name == "manifest"},
                       "training": {name: {"loss_history": model["epoch_history"], "best_epoch": model["best_epoch"]}
                                    for name, model in original.items()},
                       "inference": [{"method": item["method"], "titles": [row["title"] for row in item["top_10"][:3]]}
                                     for item in predictions]},
        "e1": e1, "e2": e2, "e3": e3, "e4": e4, "e5": e5, "e6": e6, "e7": poster_comparison(ext / "e7", read, paths),
        "e9": {**e9, "warmups": e9_config["warmups"], "repeats": e9_config["repeats"]},
        "source_sha256": paths,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("docs/notebook_evidence.json"))
    args = parser.parse_args()
    write_json(args.output, build())
    print(f"Wrote notebook evidence to {args.output}")


if __name__ == "__main__":
    main()
