"""Evaluate exploratory zero-prefix-interaction movie ranking (E6)."""

import argparse
import random
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from content_data import sha256, write_csv, write_json
from extension_artifacts import record_run
from graphsage_validation import load_catalog, open_features
from rank_validation import TOP_N, evaluate, rank_candidates
from rolling_evaluation import DEVELOPMENT, E1, load_development, read_json, split_window


SEEDS = (42, 301, 302)
CONTENT = Path("outputs/content")
DESIGN = Path("docs/e6_e7_execution.md")


def build_catalog(manifest, prefix_movies, cutoff_year):
    counts = Counter()
    catalog = []
    for movie, row in sorted(manifest.items()):
        years = re.search(r"(?:\s*\(\d{4}\))+\s*$", row["title"])
        if movie in prefix_movies:
            counts["prefix_interactions"] += 1
        elif not years or years.group().count("(") != 1:
            counts["missing_or_ambiguous_year"] += 1
        elif int(years.group().strip()[1:-1]) >= cutoff_year:
            counts["cutoff_year_or_later"] += 1
        else:
            catalog.append(movie)
    return catalog, dict(counts)


def cold_cases(period, prefix_users, catalog):
    cases = {}
    counts = Counter()
    for user, movie, rating, _ in period:
        if user not in prefix_users:
            counts["unknown_user"] += 1
        elif movie not in catalog:
            counts["outside_cold_catalog"] += 1
        else:
            counts["eligible_events"] += 1
            case = cases.setdefault(user, {"candidates": catalog, "relevance":
                                         {"primary": set(), "secondary": set(), "sparse": set()}})
            case["relevance"]["secondary"].add(movie)
            if rating >= 4:
                case["relevance"]["primary"].add(movie)
    return dict(sorted(cases.items())), dict(counts)


def unit_vectors(values):
    magnitude = np.linalg.norm(values, axis=-1, keepdims=True)
    return np.divide(values, magnitude, out=np.zeros_like(values), where=magnitude > 0)


def centroid_scores(positive_movies, vectors, availability, catalog, cold_vectors):
    items = [vectors[movie] for movie in sorted(positive_movies) if availability[movie]]
    profile = unit_vectors(unit_vectors(np.stack(items)).mean(axis=0)) if items else None
    usable = profile is not None and np.any(profile)
    scores = cold_vectors @ profile if usable else np.zeros(len(catalog), dtype=np.float32)
    return scores, bool(usable)


def metrics_for(cases, ranks):
    metrics = evaluate(cases, ranks)
    return {key: metrics[key] for key in ("primary", "secondary")}


def run_window(window, development, manifest, exports, output):
    prefix, period = split_window(development, window["cutoff"], window["end"])
    year = datetime.fromtimestamp(window["cutoff"], timezone.utc).year
    prefix_movies = {movie for _, movie, _, _ in prefix}
    catalog, excluded = build_catalog(manifest, prefix_movies, year)
    pool = set(catalog)
    prefix_users = {user for user, _, _, _ in prefix}
    cases, exclusions = cold_cases(period, prefix_users, pool)
    positives = defaultdict(set)
    for user, movie, rating, _ in prefix:
        if rating >= 4:
            positives[user].add(movie)
    output.mkdir()
    write_json(output / "catalog.json", catalog)
    matrices = {name: unit_vectors(np.stack([vectors[movie] for movie in catalog])) if catalog else None
                for name, (vectors, _) in exports.items()}
    rankings = {name: {} for name in ("poster", "plot", "multimodal")}
    nonempty = Counter()
    timing = []
    for user in cases:
        started = perf_counter()
        scores = {}
        for name, (vectors, flag) in exports.items():
            scores[name], usable = centroid_scores(positives[user], vectors, flag, catalog, matrices[name])
            nonempty[name] += usable
        scores["multimodal"] = (scores["poster"] + scores["plot"]) * 0.5
        for name, values in scores.items():
            rankings[name][user] = rank_candidates(pool, dict(zip(catalog, values)))
        timing.append(perf_counter() - started)
    for seed in SEEDS:
        rng = random.Random(seed)
        rankings[f"uniform_{seed}"] = {user: rng.sample(catalog, min(TOP_N, len(catalog))) for user in cases}
    results = {name: metrics_for(cases, rank) for name, rank in rankings.items()}
    primary = results["multimodal"]["primary"]
    report = {"window": window["window"], "cold_catalog": len(catalog), "catalog_exclusions": excluded,
              "feature_availability": {name: sum(bool(flags[movie]) for movie in catalog) for name, (_, flags) in exports.items()},
              "both_available": sum(bool(exports["poster"][1][m] and exports["plot"][1][m]) for m in catalog),
              "eligible_users": len(cases), "events": len(period), "event_counts": exclusions,
              "empty_centroids": {name: len(cases) - nonempty[name] for name in exports},
              "thin_support": primary["users"] < 10 or primary["relevant_pairs"] < 25,
              "median_joint_content_query_seconds": statistics.median(timing) if timing else None,
              "metric_deltas_multimodal": {other: {metric: primary[metric] - results[other]["primary"][metric]
                                           if primary[metric] is not None else None for metric in ("recall_at_10", "ndcg_at_10")}
                                           for other in ("poster", "plot")},
              "metrics": results}
    write_json(output / "rankings.json", rankings)
    write_json(output / "relevance.json", {user: {cohort: sorted(values) for cohort, values in case["relevance"].items()
                                           if cohort != "sparse"} for user, case in cases.items()})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    started = perf_counter()
    torch.set_num_threads(1)
    development, windows = load_development()
    manifest_path = DEVELOPMENT / "movie_manifest.csv"
    manifest = load_catalog(manifest_path)
    paths = {"poster": CONTENT / "poster/features.npz", "plot": CONTENT / "text/features.npz"}
    original = Path("outputs/graphsage/validation/config.json")
    expected = read_json(original)["inputs"]
    if sha256(manifest_path) != expected["manifest_sha256"]:
        raise ValueError("Manifest has changed")
    exports = {}
    for name, width, flag, key in (("poster", 512, "has_poster", "poster"), ("plot", 128, "has_plot", "text")):
        exports[name], info = open_features(paths[name], manifest, width, flag)
        if info["sha256"] != expected[key]["sha256"]:
            raise ValueError(f"Original {name} export has changed")
    output = args.output_dir
    record_run(output, [DESIGN, original, manifest_path, DEVELOPMENT / "train.csv", DEVELOPMENT / "validation.csv",
                        E1 / "config.json", E1 / "coverage.json", *paths.values()],
               [f"scripts/{name}.py" for name in ("cold_start", "rolling_evaluation", "temporal_coverage", "graphsage_validation",
                                                  "rank_validation", "content_data", "extension_artifacts")],
               {"stage": "E6", "seeds": SEEDS, "evaluation": "E2 windows with a cold catalog", "parameters": 0})
    reports = [run_window(window, development, manifest, exports, output / window["window"]) for window in windows]
    rows = [{"window": report["window"], "method": method, "cohort": cohort, **values} for report in reports
            for method, result in report["metrics"].items() for cohort, values in result.items()]
    uniform = []
    for report in reports:
        for cohort in ("primary", "secondary"):
            for metric in ("recall_at_10", "ndcg_at_10"):
                values = [report["metrics"][f"uniform_{seed}"][cohort][metric] for seed in SEEDS]
                uniform.append(dict(window=report["window"], cohort=cohort, metric=metric,
                                    mean=statistics.mean(values) if values[0] is not None else None,
                                    sample_sd=statistics.stdev(values) if values[0] is not None else None))
    write_csv(output / "ranking_metrics.csv", tuple(rows[0]), rows)
    write_csv(output / "uniform_summary.csv", tuple(uniform[0]), uniform)
    write_json(output / "summary.json", {"label": "exploratory cold-catalog ranking", "windows": reports, "uniform": uniform,
               "wall_seconds": perf_counter() - started})


if __name__ == "__main__":
    main()
