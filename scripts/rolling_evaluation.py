"""Run exploratory E2 rankings on the three coverage-selected development windows."""

import argparse
import hashlib
import json
import math
import platform
import shlex
import shutil
import statistics
import subprocess
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from content_data import sha256, write_csv, write_json
from graphsage_validation import (
    EPOCHS, HIDDEN, LEARNING_RATE, SEED, SMOKE_EPOCHS, WEIGHT_DECAY, GraphSAGE,
    candidate_rankings, check_graph, load_catalog, mean_graph, modality_features,
    normalized_feature_arrays, open_features, split_edges,
)
from rank_validation import (
    NEIGHBOURS, evaluate, evaluation_cases, item_neighbours, knn_scores, rank_candidates,
    read_ratings, training_history,
)
from temporal_coverage import scan_windows, select_windows


MODELS = ("popularity", "item_item_knn", "random", "multimodal")
E1 = Path("outputs/extensions/e1")
DEVELOPMENT = Path("outputs/latest-small")
SOURCES = tuple(Path("scripts") / f"{name}.py" for name in (
    "rolling_evaluation", "graphsage_validation", "rank_validation", "temporal_coverage", "content_data",
))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def split_window(development, cutoff, end):
    if cutoff >= end or not development or end > development[-1][3]:
        raise ValueError("Rolling boundaries fall outside the chronological development pool")
    return [row for row in development if row[3] <= cutoff], [row for row in development if cutoff < row[3] <= end]


def load_development():
    plan = read_json(E1 / "coverage.json")
    e1_config = read_json(E1 / "config.json")
    for path, digest in e1_config["input_sha256"].items():
        if sha256(Path(path)) != digest:
            raise ValueError(f"E1 input changed: {path}")
    development = read_ratings(DEVELOPMENT / "train.csv") + read_ratings(DEVELOPMENT / "validation.csv")
    summary = read_json(DEVELOPMENT / "summary.json")["splits"]
    if len(development) != e1_config["pretest_events"] or development[-1][3] != summary["validation_cutoff"]:
        raise ValueError("Development pool differs from the original train and validation files")
    scan = scan_windows(development)
    selected = select_windows(scan)
    if (len(selected) != 3 or selected != plan["selected_windows"]
            or scan != [{k: v for k, v in row.items() if k != "selected"} for row in plan["windows"]]):
        raise ValueError("Rolling selection differs from the approved E1 plan")
    return development, [row for row in scan if row["window"] in selected]


def fit_final(features, train_graph, positive, negative, user_count, epochs, *, seed=SEED, objective=None):
    torch.manual_seed(seed)
    model = GraphSAGE(user_count, features.shape[1])
    initial_sha = hashlib.sha256()
    for parameter in model.state_dict().values():
        initial_sha.update(parameter.numpy().tobytes())
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    pairs = torch.cat((positive, negative))
    labels = torch.cat((torch.ones(len(positive)), torch.zeros(len(negative))))
    started = perf_counter()
    history = []
    model.train()
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        users, movies = model.encode(features, train_graph)
        logits = (users[pairs[:, 0]] * movies[pairs[:, 1]]).sum(dim=1) / math.sqrt(HIDDEN)
        loss = F.binary_cross_entropy_with_logits(logits, labels) if objective is None else objective(logits)
        loss.backward()
        optimizer.step()
        history.append({"epoch": epoch, "loss": float(loss.detach())})
    training_seconds = perf_counter() - started
    if not all(math.isfinite(row["loss"]) for row in history):
        raise ValueError("Non-finite training loss")
    return model, history, training_seconds, initial_sha.hexdigest()


def support(metrics):
    return {group: {field: row[field] for field in ("users", "relevant_pairs", "distinct_relevant_movies")}
            for group, row in metrics.items()}


def run_window(window, development, exports, epochs, output):
    train, period = split_window(development, window["cutoff"], window["end"])
    history, popularity = training_history(train)
    cases, coverage = evaluation_cases(period, history, popularity)
    if (len(train) != window["train_events"] or len(period) != window["window_events"]
            or coverage["eligible_events"] != window["eligible_events"]):
        raise ValueError("Rolling prefix or evaluation coverage differs from E1")
    users, movies = sorted(history), sorted(popularity)
    upos, mpos = ({node: i for i, node in enumerate(ids)} for ids in (users, movies))
    edges = split_edges(history, movies, period)
    heldout = {(u, m) for u, m, _, _ in period}
    prefix = {(u, m) for u, m, _, _ in train}
    message, positives, negatives, snapshot = (edges[name] for name in
                                               ("message_passing", "supervised_positive", "supervised_negative", "validation_graph"))
    if (set(snapshot) != prefix or set(message) | set(positives) != prefix or set(message) & set(positives)
            or set(negatives) & prefix or len(set(negatives)) != len(negatives)
            or [u for u, _ in positives] != [u for u, _ in negatives]):
        raise ValueError("Rolling supervision or graph diverges from the prefix")
    train_graph, eval_graph = (mean_graph(pairs, upos, mpos, "cpu") for pairs in (message, snapshot))
    check_graph(train_graph, set(message), users, movies, heldout | set(positives) | set(negatives))
    check_graph(eval_graph, prefix, users, movies, heldout)
    positive = torch.tensor([(upos[u], mpos[m]) for u, m in positives])
    negative = torch.tensor([(upos[u], mpos[m]) for u, m in negatives])
    indexed_edges = {name: np.asarray(pairs, dtype="<i8") for name, pairs in edges.items()}
    output.mkdir()
    np.savez_compressed(output / "edges.npz", **indexed_edges)
    case_rows = {u: {"candidates": sorted(case["candidates"]),
                     "relevance": {group: sorted(ids) for group, ids in case["relevance"].items()}}
                 for u, case in cases.items()}
    write_json(output / "cases.json", case_rows)

    rankings = {"popularity": {u: rank_candidates(case["candidates"], popularity) for u, case in cases.items()}}
    started = perf_counter()
    neighbours = item_neighbours(history, NEIGHBOURS)
    knn_fit_seconds = perf_counter() - started
    rankings["item_item_knn"] = {u: rank_candidates(case["candidates"], knn_scores(history[u], neighbours))
                                for u, case in cases.items()}
    arrays = normalized_feature_arrays(exports, movies, "cpu")
    models = {"popularity": {"fit_seconds": None}, "item_item_knn": {"fit_seconds": knn_fit_seconds}}
    for variant in MODELS[2:]:
        features = modality_features(variant, arrays, len(movies), "cpu")
        model, curve, elapsed, initial_sha = fit_final(features, train_graph, positive, negative, len(users), epochs)
        checkpoint = output / f"{variant}.pt"
        torch.save({"state_dict": model.state_dict(), "epoch": epochs, "variant": variant,
                    "user_ids": users, "movie_ids": movies, "input_width": features.shape[1]}, checkpoint)
        rankings[variant] = candidate_rankings(model, features, eval_graph, cases, upos, movies)
        models[variant] = {"training_seconds": elapsed, "parameters": sum(p.numel() for p in model.parameters()),
                           "input_width": features.shape[1], "initial_sha256": initial_sha,
                           "checkpoint_sha256": sha256(checkpoint), "final_epoch": epochs, "loss_history": curve}
        print(f"{window['window']} {variant} epoch {epochs} in {elapsed:.3f}s", flush=True)
    for field in ("input_width", "initial_sha256", "parameters"):
        if models["random"][field] != models["multimodal"][field]:
            raise ValueError(f"GraphSAGE controls differ on {field}")

    per_user = []
    for name, results in rankings.items():
        if results.keys() != cases.keys():
            raise ValueError(f"Unexpected evaluation cohort for {name}")
        models[name]["metrics"] = evaluate(cases, results)
        for u, case in cases.items():
            for cohort, metrics in evaluate({u: case}, {u: results[u]}).items():
                per_user.append({"model": name, "userId": u, "cohort": cohort, **metrics})
    common = support(models["popularity"]["metrics"])
    if any(support(row["metrics"]) != common for row in models.values()):
        raise ValueError("Support changed across model variants")
    for group in ("primary", "sparse"):
        if tuple(common[group].values()) != tuple(window[f"{group}_{k}"] for k in ("users", "pairs", "movies")):
            raise ValueError(f"{group} support differs from E1")
    write_json(output / "rankings.json", rankings)
    write_csv(output / "per_user.csv", tuple(per_user[0]), per_user)
    report = {"window": window, "coverage": coverage, "support": common, "models": models,
              "case_sha256": sha256(output / "cases.json"), "prefix_max_timestamp": max(row[3] for row in train),
              "evaluation_min_timestamp": min(row[3] for row in period),
              "edge_counts": {name: len(pairs) for name, pairs in edges.items()},
              "edge_sha256": {name: hashlib.sha256(pairs.tobytes()).hexdigest() for name, pairs in indexed_edges.items()},
              "negative_pairs_later_observed": len(set(negatives) & heldout)}
    write_json(output / "metrics.json", report)
    return report, {u for u, case in cases.items() if case["relevance"]["primary"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    started = perf_counter()
    torch.set_num_threads(2)
    development, windows = load_development()
    manifest = DEVELOPMENT / "movie_manifest.csv"
    catalog = load_catalog(manifest)
    feature_paths = {name: Path(f"outputs/content/{name}/features.npz") for name in ("text", "poster")}
    original_config = Path("outputs/graphsage/validation/config.json")
    expected = read_json(original_config)["inputs"]
    if sha256(manifest) != expected["manifest_sha256"]:
        raise ValueError("Manifest differs from the original experiment")
    exports = {}
    for name, width, flag in (("poster", 512, "has_poster"), ("text", 128, "has_plot")):
        exports[name], report = open_features(feature_paths[name], catalog, width, flag)
        if report["sha256"] != expected[name]["sha256"]:
            raise ValueError(f"{name} export differs from the original experiment")
    epochs = SMOKE_EPOCHS if args.smoke else EPOCHS
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    (output / "source").mkdir()
    for path in SOURCES:
        shutil.copyfile(path, output / "source" / path.name)
    command = [".venv/bin/python", "-B", "scripts/rolling_evaluation.py", "--output-dir", str(output)]
    if args.smoke:
        command.append("--smoke")
    config = {"stage": "E2", "label": "exploratory rolling evaluation", "smoke": args.smoke, "epochs": epochs,
              "checkpoint_rule": "final epoch only", "seed": SEED, "device": "cpu", "torch_threads": 2,
              "optimizer": "Adam", "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY, "hidden": HIDDEN,
              "knn_neighbours": NEIGHBOURS, "development_events": len(development), "p100": development[-1][3],
              "development_pool": ["original train", "original validation"], "original_test_used": False,
              "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "source_sha256": {str(path): sha256(path) for path in SOURCES},
              "input_sha256": {str(path): sha256(path) for path in (DEVELOPMENT / "train.csv", DEVELOPMENT / "validation.csv",
                               DEVELOPMENT / "summary.json", manifest, *feature_paths.values(), E1 / "coverage.json",
                               E1 / "config.json", original_config, Path("EXTENSION_PROTOCOL.md"))},
              "versions": {"python": platform.python_version(), "platform": platform.platform(),
                           "torch": torch.__version__, "numpy": np.__version__}, "command": shlex.join(command)}
    write_json(output / "config.json", config)
    reports = {}
    cohorts = {}
    for window in windows:
        name = window["window"]
        reports[name], cohorts[name] = run_window(window, development, exports, epochs, output / name)
    table = [{"window": name, "model": model, "cohort": cohort, **values}
             for name, report in reports.items() for model, result in report["models"].items()
             for cohort, values in result["metrics"].items()]
    write_csv(output / "window_metrics.csv", tuple(table[0]), table)
    means = [{"model": model, "cohort": cohort, "metric": metric, "equal_window_mean": statistics.mean(
              row[metric] for row in table if row["model"] == model and row["cohort"] == cohort)}
             for model in MODELS for cohort in ("primary", "secondary", "sparse")
             for metric in (("recall_at_10",) if cohort == "sparse" else ("recall_at_10", "ndcg_at_10"))]
    write_csv(output / "equal_window_means.csv", tuple(means[0]), means)
    write_json(output / "summary.json", {"smoke": args.smoke, "windows": reports, "equal_window_means": means,
               "primary_user_memberships": sum(map(len, cohorts.values())),
               "distinct_primary_users": len(set().union(*cohorts.values())),
               "primary_user_overlap": {f"{a} / {b}": len(cohorts[a] & cohorts[b]) for a, b in combinations(cohorts, 2)},
               "wall_seconds": perf_counter() - started})


if __name__ == "__main__":
    main()
