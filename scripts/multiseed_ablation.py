"""Repeat the matched feature comparison on original validation (E3)."""

import argparse
import json
import statistics
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch

from content_data import write_csv, write_json
from extension_artifacts import record_run
from graphsage_ablation import run


SEEDS = (101, 102, 103, 104, 105)


def summarize_rows(rows):
    groups = sorted({(row["cohort"], row["metric"]) for row in rows})
    summary = []
    for cohort, metric in groups:
        group = [row for row in rows if (row["cohort"], row["metric"]) == (cohort, metric)]
        row = {"cohort": cohort, "metric": metric, "seeds": len(group)}
        for column in ("control", "content", "content_minus_control"):
            values = [item[column] for item in group if item[column] is not None]
            row[f"{column}_mean"] = statistics.mean(values) if values else None
            row[f"{column}_sample_sd"] = statistics.stdev(values) if len(values) > 1 else None
        summary.append(row)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    started = perf_counter()
    torch.set_num_threads(2)
    paths = {"split_dir": Path("outputs/latest-small"), "baselines": Path("outputs/ranking/validation_metrics.json"),
             "text": Path("outputs/content/text/features.npz"), "poster": Path("outputs/content/poster/features.npz")}
    record_run(args.output_dir, [*[paths["split_dir"] / filename for filename in
                                  ("train.csv", "validation.csv", "movie_manifest.csv", "summary.json")],
                                 paths["baselines"], paths["text"], paths["poster"], "EXTENSION_PROTOCOL.md",
                                 "outputs/graphsage/validation/edges.npz", "outputs/graphsage/validation/config.json"],
               [f"scripts/{name}.py" for name in ("multiseed_ablation", "graphsage_ablation", "graphsage_validation",
                                                  "rank_validation", "content_data", "extension_artifacts")],
               {"stage": "E3", "seeds": SEEDS, "evaluation": "original validation", "epochs": 25})
    per_seed, timings, fingerprints = [], [], []
    for seed in SEEDS:
        output = args.output_dir / str(seed)
        result = run(SimpleNamespace(**paths, output_dir=output, smoke=False), seed=seed)
        config = json.loads((output / "config.json").read_text())
        fingerprints.append({"edges": config["edge_hashes"], "candidates": config["inputs"]["candidate_lists_sha256"]})
        per_seed.extend({"seed": seed, **row} for row in result["paired"])
        timings.extend({"seed": seed, "variant": name, **{key: row[key] for key in
                       ("best_epoch", "trainable_parameters", "training_seconds")}} for name, row in result["models"].items())
    if any(item != fingerprints[0] for item in fingerprints[1:]):
        raise ValueError("E3 supervision or candidates changed across seeds")
    summary = summarize_rows(per_seed)
    for name, rows in (("paired_runs", per_seed), ("paired_summary", summary), ("runtime", timings)):
        write_csv(args.output_dir / f"{name}.csv", tuple(rows[0]), rows)
    write_json(args.output_dir / "summary.json", {"label": "exploratory validation", "seeds": SEEDS,
               "wall_seconds": perf_counter() - started, "aggregate": summary, "runs": timings})


if __name__ == "__main__":
    main()
