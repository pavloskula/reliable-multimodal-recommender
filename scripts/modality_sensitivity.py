"""Measure exploratory missing-modality sensitivity on original validation (E4)."""

import argparse
import json
import random
import statistics
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch

from content_data import write_csv, write_json
from extension_artifacts import record_run
from final_evaluation import load_graph, load_model
from graphsage_validation import candidate_rankings, modality_features, normalized_feature_arrays, run_inputs
from rank_validation import TOP_N, evaluate


SEEDS = (201, 202, 203, 204, 205)
FRACTIONS = (0, 10, 25, 50, 75, 100)
CONDITIONS = {"posters": (True, False), "plots": (False, True), "both": (True, True)}


def mask_order(eligible, seed):
    order = sorted(eligible)
    random.Random(seed).shuffle(order)
    return order


def mask_prefix(order, percent):
    return order[:len(order) * percent // 100]


def series_summary(rows):
    result = []
    for mode in CONDITIONS:
        for percent in FRACTIONS:
            same = [row for row in rows if row["mode"] == mode and row["percent"] == percent]
            point = {"mode": mode, "percent": percent, "seeds": len(same)}
            for name in ("recall_at_10", "ndcg_at_10", "sparse_recall_at_10", "overlap"):
                values = [row[name] for row in same if row[name] is not None]
                point[f"{name}_mean"] = statistics.mean(values) if values else None
                point[f"{name}_min"] = min(values, default=None)
                point[f"{name}_max"] = max(values, default=None)
                point[f"{name}_sample_sd"] = statistics.stdev(values) if len(values) > 1 else None
            result.append(point)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    opts = parser.parse_args()
    started = perf_counter()
    torch.set_num_threads(2)
    validation = Path("outputs/graphsage/validation")
    args = SimpleNamespace(split_dir=Path("outputs/latest-small"), baselines=Path("outputs/ranking/validation_metrics.json"),
                           text=Path("outputs/content/text/features.npz"), poster=Path("outputs/content/poster/features.npz"),
                           variants=["multimodal"])
    users, movies, history, window, cases, coverage, _, exports, inputs = run_inputs(args)
    config = json.loads((validation / "config.json").read_text())
    result = json.loads((validation / "multimodal_metrics.json").read_text())
    if config["inputs"] != inputs or result["best_epoch"] != 19:
        raise ValueError("E4 must use the original validation configuration and epoch-19 model")
    graph, upos, _ = load_graph(validation / "edges.npz", config, users, movies, history, {(u, m) for u, m, _, _ in window})
    model = load_model(validation / "multimodal.pt", "multimodal", result, users, movies)
    arrays = normalized_feature_arrays(exports, movies, "cpu")
    mpos = {movie: i for i, movie in enumerate(movies)}
    eligible = {movie for case in cases.values() for movie in case["candidates"]
                if exports["poster"][1][movie] and exports["text"][1][movie]}
    orders = {seed: mask_order(eligible, seed) for seed in SEEDS}
    overlap_users = [user for user, case in cases.items() if len(case["candidates"]) >= TOP_N]
    output = opts.output_dir
    record_run(output, [*[args.split_dir / f for f in ("train.csv", "validation.csv", "summary.json", "movie_manifest.csv")],
                        args.baselines, args.poster, args.text, "EXTENSION_PROTOCOL.md", *[validation / f for f in
                        ("config.json", "edges.npz", "multimodal.pt", "multimodal_metrics.json", "multimodal_rankings.json")]],
               [f"scripts/{name}.py" for name in ("modality_sensitivity", "graphsage_validation", "final_evaluation",
                                                  "rank_validation", "content_data", "extension_artifacts")],
               {"stage": "E4", "evaluation": "original validation", "seeds": SEEDS, "fractions_percent": FRACTIONS,
                "checkpoint_epoch": 19, "parameters": sum(p.numel() for p in model.parameters()), "inputs": inputs,
                "eligible_movies": len(eligible), "overlap_users": len(overlap_users), "coverage": coverage})
    write_json(output / "mask_order.json", orders)
    observed = candidate_rankings(model, modality_features("multimodal", arrays, len(movies), "cpu"), graph, cases, upos, movies)
    if observed != {int(u): rank for u, rank in json.loads((validation / "multimodal_rankings.json").read_text()).items()}:
        raise ValueError("Unmasked E4 rankings differ from saved validation rankings")

    evaluations = {"observed": {"metrics": evaluate(cases, observed), "rankings": observed, "overlap": 1.0}}
    rows = []
    for seed, order in orders.items():
        for percent in FRACTIONS:
            indices = [mpos[movie] for movie in mask_prefix(order, percent)]
            for mode, flags in CONDITIONS.items():
                key = "observed" if percent == 0 else f"{mode}_{percent}_{'shared' if percent == 100 else seed}"
                if key not in evaluations:
                    features = modality_features("multimodal", arrays, len(movies), "cpu", indices, *flags)
                    rank = candidate_rankings(model, features, graph, cases, upos, movies)
                    overlap = statistics.mean(len(set(rank[u]) & set(observed[u])) / TOP_N for u in overlap_users)
                    evaluations[key] = {"metrics": evaluate(cases, rank), "rankings": rank, "overlap": overlap}
                entry = evaluations[key]
                primary, sparse = (entry["metrics"][name] for name in ("primary", "sparse"))
                rows.append({"seed": seed, "percent": percent, "mode": mode, "masked_movies": len(indices),
                             "recall_at_10": primary["recall_at_10"], "ndcg_at_10": primary["ndcg_at_10"],
                             "sparse_recall_at_10": sparse["recall_at_10"], "overlap": entry["overlap"],
                             "users": primary["users"], "pairs": primary["relevant_pairs"], "sparse_users": sparse["users"],
                             "sparse_pairs": sparse["relevant_pairs"], "overlap_users": len(overlap_users), "evaluation": key})
    summary = series_summary(rows)
    write_csv(output / "mask_runs.csv", tuple(rows[0]), rows)
    write_csv(output / "sensitivity.csv", tuple(summary[0]), summary)
    write_json(output / "evaluations.json", evaluations)
    write_json(output / "summary.json", {"label": "exploratory validation", "wall_seconds": perf_counter() - started,
               "unique_forward_passes": len(evaluations), "curves": summary})


if __name__ == "__main__":
    main()
