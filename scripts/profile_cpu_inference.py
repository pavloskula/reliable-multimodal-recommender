"""Profile train-only CPU inference using the existing multimodal checkpoint (E9)."""

import argparse
import statistics
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch

from content_data import write_csv, write_json
from extension_artifacts import record_run
from final_evaluation import load_graph, load_model
from graphsage_validation import candidate_rankings, modality_features, normalized_feature_arrays, run_inputs
from rank_validation import rank_candidates, read_ratings, training_history
from rolling_evaluation import read_json


def measure(operation, warmups=3, repeats=30):
    for _ in range(warmups):
        operation()
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        operation()
        samples.append((perf_counter() - start) * 1000)
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    opts = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    started = perf_counter()
    args = SimpleNamespace(split_dir=Path("outputs/latest-small"), baselines=Path("outputs/ranking/validation_metrics.json"),
                           text=Path("outputs/content/text/features.npz"), poster=Path("outputs/content/poster/features.npz"),
                           variants=["multimodal"])
    root = Path("outputs/graphsage/validation")
    users, movies, history, validation, _, _, _, exports, inputs = run_inputs(args)
    config = read_json(root / "config.json")
    if config["inputs"] != inputs:
        raise ValueError("Training snapshot or features differ from the original validation run")
    graph, upos, _ = load_graph(root / "edges.npz", config, users, movies, history, {(u, m) for u, m, _, _ in validation})
    model = load_model(root / "multimodal.pt", "multimodal", read_json(root / "multimodal_metrics.json"), users, movies)
    features = modality_features("multimodal", normalized_feature_arrays(exports, movies, "cpu"), len(movies), "cpu")
    user = users[0]
    pool = set(movies)
    candidates = pool - history[user]
    cases = {user: {"candidates": candidates}}
    _, popularity = training_history(read_ratings(args.split_dir / "train.csv"))
    setup_seconds = perf_counter() - started

    started = perf_counter()
    with torch.inference_mode():
        user_vectors, movie_vectors = model.encode(features, graph)
    cache_seconds = perf_counter() - started

    def full():
        return candidate_rankings(model, features, graph, cases, upos, movies)[user]

    def cached():
        with torch.inference_mode():
            scores = (user_vectors[[upos[user]]] @ movie_vectors.T)[0].numpy()
        return rank_candidates(candidates, dict(zip(movies, scores)))

    def fallback():
        return rank_candidates(pool, popularity)

    if full() != cached():
        raise ValueError("Cached inference changed the top-10 ranking")
    output = opts.output_dir
    record_run(output, [args.baselines, args.text, args.poster, *[args.split_dir / f for f in
                       ("train.csv", "validation.csv", "summary.json", "movie_manifest.csv")],
                       *[root / f for f in ("config.json", "edges.npz", "multimodal.pt", "multimodal_metrics.json")]],
               [f"scripts/{name}.py" for name in ("profile_cpu_inference", "rolling_evaluation", "rank_validation",
                 "graphsage_validation", "final_evaluation", "content_data", "extension_artifacts")],
               {"stage": "E9", "warmups": 3, "repeats": 30, "checkpoint_epoch": 19,
                "parameters": sum(p.numel() for p in model.parameters()), "deterministic_algorithms": True})
    summary, raw = [], []
    for name, operation, count in (("known_user_graph_refresh", full, len(candidates)),
                                   ("known_user_cached_graph", cached, len(candidates)),
                                   ("unknown_user_popularity", fallback, len(pool))):
        samples = measure(operation)
        summary.append({"operation": name, "candidates": count, "median_ms": statistics.median(samples),
                        "p95_ms": statistics.quantiles(samples, n=20, method="inclusive")[-1]})
        raw.extend({"operation": name, "milliseconds": duration} for duration in samples)
    write_csv(output / "timings.csv", tuple(raw[0]), raw)
    write_json(output / "summary.json", {"label": "exploratory local microbenchmark", "setup_seconds": setup_seconds,
               "cache_build_seconds": cache_seconds, "timings": summary})


if __name__ == "__main__":
    main()
