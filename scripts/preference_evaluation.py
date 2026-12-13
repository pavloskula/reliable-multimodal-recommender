"""Compare interaction and rating-aware losses on the saved E2 windows (E5)."""

import argparse
import hashlib
from collections import Counter
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from content_data import sha256, write_csv, write_json
from extension_artifacts import record_run
from graphsage_ablation import compare
from graphsage_validation import (EPOCHS, candidate_rankings, check_graph, load_catalog, mean_graph,
                                   modality_features, normalized_feature_arrays, open_features)
from multiseed_ablation import summarize_rows
from rank_validation import evaluate, evaluation_cases, rank_candidates, training_history
from rolling_evaluation import load_development, fit_final, read_json, split_window, support


SEEDS = (42, 301, 302)
WEAK_WEIGHT = 0.25
E2 = Path("outputs/extensions/e2/full")
DESIGN = Path("docs/e5_design.md")
AMENDMENT = Path("docs/e5_runtime_amendment.md")


def preference_loss(logits, observed_labels):
    observed, unobserved = logits.split(len(observed_labels))
    loss = F.binary_cross_entropy_with_logits(observed, observed_labels)
    high = observed_labels.bool()
    if high.any():
        loss = loss + WEAK_WEIGHT * F.softplus(unobserved[high] - observed[high]).mean()
    return loss


def objective_columns(row):
    return {key.replace("content", "preference").replace("control", "interaction"): value for key, value in row.items()}


def setting_for_window(window, development, previous, exports, *, feature_variant="multimodal"):
    prefix, period = split_window(development, window["cutoff"], window["end"])
    history, popularity = training_history(prefix)
    cases, _ = evaluation_cases(period, history, popularity)
    source = E2 / window["window"]
    if sha256(source / "cases.json") != previous["case_sha256"]:
        raise ValueError("E2 candidate record changed")
    expected_cases = {str(u): {"candidates": sorted(case["candidates"]),
                              "relevance": {group: sorted(ids) for group, ids in case["relevance"].items()}}
                      for u, case in cases.items()}
    if expected_cases != read_json(source / "cases.json"):
        raise ValueError("E5 candidate or relevance sets differ from E2")
    with np.load(source / "edges.npz", allow_pickle=False) as archive:
        if {key: hashlib.sha256(archive[key].tobytes()).hexdigest() for key in archive.files} != previous["edge_sha256"]:
            raise ValueError("E2 supervision or graphs changed")
        message, positives, negatives, snapshot = (list(map(tuple, archive[key].tolist())) for key in
            ("message_passing", "supervised_positive", "supervised_negative", "validation_graph"))
    ratings = {(u, m): rating for u, m, rating, _ in prefix}
    heldout = {(u, m) for u, m, _, _ in period}
    if (set(message) | set(positives) != set(ratings) or set(snapshot) != set(ratings) or set(negatives) & ratings.keys()
            or [u for u, _ in positives] != [u for u, _ in negatives]):
        raise ValueError("E5 samples must share the E2 training prefix and paired users")
    users, movies = sorted(history), sorted(popularity)
    upos, mpos = ({node: i for i, node in enumerate(ids)} for ids in (users, movies))
    train_graph, eval_graph = (mean_graph(edges, upos, mpos, "cpu") for edges in (message, snapshot))
    check_graph(train_graph, set(message), users, movies, heldout | set(positives) | set(negatives))
    check_graph(eval_graph, set(ratings), users, movies, heldout)
    arrays = normalized_feature_arrays(exports, movies, "cpu")
    features = modality_features(feature_variant, arrays, len(movies), "cpu")
    labels = torch.tensor([float(ratings[u, m] >= 4) for u, m in positives])
    tensors = [torch.tensor([(upos[u], mpos[m]) for u, m in pairs]) for pairs in (positives, negatives)]
    high_counts = Counter(m for _, m, rating, _ in prefix if rating >= 4)
    return features, train_graph, eval_graph, users, upos, movies, cases, labels, tensors, high_counts


def run_window(window, development, previous, exports, output):
    features, train_graph, eval_graph, users, upos, movies, cases, labels, tensors, high_counts = setting_for_window(
        window, development, previous, exports)
    output.mkdir()
    high_rankings = {u: rank_candidates(case["candidates"], high_counts) for u, case in cases.items()}
    baseline = evaluate(cases, high_rankings)
    expected = previous["support"]
    if support(baseline) != expected:
        raise ValueError("High-rating popularity support differs from E2")
    write_json(output / "high_rating_popularity.json", {"metrics": baseline, "rankings": high_rankings})
    rows, timings = [], []
    e2_reproduction = {}
    for seed in SEEDS:
        pair = {}
        for variant, objective in (("interaction", None), ("preference", partial(preference_loss, observed_labels=labels))):
            model, losses, seconds, initial = fit_final(features, train_graph, *tensors, len(users), EPOCHS,
                                                         seed=seed, objective=objective)
            ranks = candidate_rankings(model, features, eval_graph, cases, upos, movies)
            metrics = evaluate(cases, ranks)
            if support(metrics) != expected:
                raise ValueError("Preference and interaction run must share E2 support")
            if seed == 42 and variant == "interaction":
                saved = read_json(E2 / window["window"] / "rankings.json")["multimodal"]
                original_primary = previous["models"]["multimodal"]["metrics"]["primary"]
                e2_reproduction = {"changed_rankings": sum(rank != saved[str(u)] for u, rank in ranks.items()),
                                   "primary_recall_difference": metrics["primary"]["recall_at_10"] - original_primary["recall_at_10"],
                                   "primary_ndcg_difference": metrics["primary"]["ndcg_at_10"] - original_primary["ndcg_at_10"]}
            target = output / f"{seed}_{variant}"
            checkpoint = target.with_suffix(".pt")
            torch.save({"state_dict": model.state_dict(), "epoch": EPOCHS, "seed": seed, "variant": variant,
                        "user_ids": users, "movie_ids": movies, "input_width": features.shape[1]}, checkpoint)
            row = {"seed": seed, "variant": variant, "parameters": sum(p.numel() for p in model.parameters()),
                   "training_seconds": seconds, "initial_sha256": initial, "checkpoint_sha256": sha256(checkpoint)}
            timings.append({"window": window["window"], **row})
            pair[variant] = {**row, "metrics": metrics, "loss_history": losses, "rankings": ranks}
            write_json(target.with_suffix(".json"), pair[variant])
            print(f"{window['window']} seed {seed} {variant} in {seconds:.3f}s", flush=True)
        if pair["interaction"]["initial_sha256"] != pair["preference"]["initial_sha256"]:
            raise ValueError("Matched E5 pair has different initial weights")
        rows.extend({"window": window["window"], "seed": seed, **row} for row in
                    compare(pair["interaction"]["metrics"], pair["preference"]["metrics"]))
    aggregate = [{"window": window["window"], **row} for row in summarize_rows(rows)]
    labels_report = {"observed_high": int(labels.sum()), "observed_low": int(len(labels) - labels.sum()),
                     "sampled_unobserved": len(labels)}
    return rows, timings, aggregate, {"labels": labels_report, "support": expected, "high_rating_popularity": baseline,
                                      "ordinary_popularity": previous["models"]["popularity"]["metrics"],
                                      "seed42_e2_reproduction": e2_reproduction}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    started = perf_counter()
    development, windows = load_development()
    previous = read_json(E2 / "summary.json")["windows"]
    config = read_json(E2 / "config.json")
    for path, digest in config["input_sha256"].items():
        if sha256(Path(path)) != digest:
            raise ValueError(f"E2 input changed: {path}")
    catalog = load_catalog(Path("outputs/latest-small/movie_manifest.csv"))
    exports = {name: open_features(Path(f"outputs/content/{name}/features.npz"), catalog, width, flag)[0]
               for name, width, flag in (("text", 128, "has_plot"), ("poster", 512, "has_poster"))}
    output = args.output_dir
    record_run(output, [*config["input_sha256"], DESIGN, AMENDMENT, E2 / "config.json", E2 / "summary.json", *[
               E2 / w["window"] / f for w in windows for f in ("edges.npz", "cases.json", "rankings.json")]],
               [f"scripts/{name}.py" for name in ("preference_evaluation", "rolling_evaluation", "graphsage_validation",
                  "temporal_coverage", "rank_validation", "content_data", "graphsage_ablation", "multiseed_ablation", "extension_artifacts")],
               {"stage": "E5", "evaluation": "three E2 development windows", "seeds": SEEDS, "epochs": EPOCHS,
                "checkpoint_rule": "final epoch only", "weak_unobserved_weight": WEAK_WEIGHT,
                "deterministic_algorithms": True})
    results, runtimes, summary, groups = [], [], [], {}
    for window in windows:
        name = window["window"]
        paired, timings, aggregate, groups[name] = run_window(window, development, previous[name], exports, output / name)
        results.extend(paired)
        runtimes.extend(timings)
        summary.extend(aggregate)
    for name, rows in (("paired_runs", results), ("runtime", runtimes), ("paired_summary", summary)):
        renamed = [objective_columns(row) for row in rows]
        write_csv(output / f"{name}.csv", tuple(renamed[0]), renamed)
    write_json(output / "summary.json", {"label": "exploratory rolling comparison", "wall_seconds": perf_counter() - started,
               "windows": groups, "aggregate": [objective_columns(row) for row in summary]})


if __name__ == "__main__":
    main()
