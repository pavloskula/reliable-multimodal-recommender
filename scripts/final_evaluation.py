"""Freeze and score the held-out benchmark, or rank movies for one user."""

import argparse
import hashlib
import json
import shlex
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from content_data import sha256, write_csv, write_json
from graphsage_validation import (
    MASK_SEED, VARIANTS, GraphSAGE, candidate_rankings, check_graph, load_catalog,
    mean_graph, modality_features, normalized_feature_arrays, open_features, stress_plan, stress_test,
)
from rank_validation import (
    NEIGHBOURS, TOP_N, evaluate, evaluation_cases, item_neighbours, knn_scores,
    rank_candidates, read_ratings, training_history,
)

TEST_MASK_SEED = 44
DEMO_MODEL = "multimodal"
UNKNOWN_USER = 999999
DEVICE = "cpu"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_once(path, data):
    with path.open("x", encoding="utf-8") as output:
        json.dump(data, output, indent=2)
        output.write("\n")


def input_paths():
    split = Path("outputs/latest-small")
    validation = Path("outputs/graphsage/validation")
    return {
        **{name: split / f"{name}.csv" for name in ("train", "validation", "test")},
        "split_summary": split / "summary.json", "manifest": split / "movie_manifest.csv",
        "text": Path("outputs/content/text/features.npz"), "poster": Path("outputs/content/poster/features.npz"),
        "text_config": Path("outputs/content/text/config.json"), "encoder_audit": Path("outputs/content/audit/audit.json"),
        "baseline_validation": Path("outputs/ranking/validation_metrics.json"),
        "validation_config": validation / "config.json", "validation_metrics": validation / "validation_metrics.json",
        "validation_mask": validation / "stress_mask.json", "edges": validation / "edges.npz",
        **{f"checkpoint_{variant}": validation / f"{variant}.pt" for variant in VARIANTS},
        "protocol": Path("EXPERIMENT_PROTOCOL.md"),
        **{f"code_{name}": Path(f"scripts/{name}.py") for name in
           ("final_evaluation", "rank_validation", "graphsage_validation", "content_data")},
    }


def verify_files(record, names=None):
    for name in record["files"] if names is None else names:
        source = record["files"][name]
        if sha256(Path(source["path"])) != source["sha256"]:
            raise ValueError(f"Frozen input changed: {source['path']}")


def train_inputs(paths):
    train = read_ratings(paths["train"])
    catalog = load_catalog(paths["manifest"])
    history, popularity = training_history(train)
    return train, catalog, history, popularity, sorted(history), sorted(popularity)


def feature_arrays(paths, catalog, movies):
    exports = {name: open_features(paths[name], catalog, width, flag)[0] for name, width, flag in
               (("poster", 512, "has_poster"), ("text", 128, "has_plot"))}
    return normalized_feature_arrays(exports, movies, DEVICE)


def load_graph(path, config, users, movies, history, heldout=()):
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    if ({name: len(pairs) for name, pairs in arrays.items()} != config["edge_counts"]
            or {name: hashlib.sha256(pairs.tobytes()).hexdigest() for name, pairs in arrays.items()} != config["edge_hashes"]):
        raise ValueError("Stored edges disagree with the validation configuration")
    observed = {(user, movie) for user, seen in history.items() for movie in seen}
    edge_sets = {name: set(map(tuple, values.tolist())) for name, values in arrays.items()}
    message, positives, negatives, snapshot = (edge_sets[name] for name in
                                                ("message_passing", "supervised_positive", "supervised_negative", "validation_graph"))
    negative_users = [user for user, _ in arrays["supervised_negative"]]
    positive_users = [user for user, _ in arrays["supervised_positive"]]
    if (snapshot != observed or message | positives != observed or message & positives or negatives & observed
            or len(negatives) != len(negative_users) or negative_users != positive_users):
        raise ValueError("Stored graph and supervised samples fail the training-only checks")
    if snapshot & set(heldout):
        raise ValueError("A held-out test pair is in the pre-cutoff graph")
    upos = {user: i for i, user in enumerate(users)}
    mpos = {movie: i for i, movie in enumerate(movies)}
    message_graph = mean_graph(arrays["message_passing"].tolist(), upos, mpos, DEVICE)
    check_graph(message_graph, message, users, movies, positives | negatives | set(heldout))
    graph = mean_graph(arrays["validation_graph"].tolist(), upos, mpos, DEVICE)
    check_graph(graph, observed, users, movies, set(heldout))
    return graph, upos, len(negatives & set(heldout))


def candidate_hash(cases):
    ids = {user: sorted(case["candidates"]) for user, case in cases.items()}
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def recorded_command(action, output_dir):
    return shlex.join([".venv/bin/python", "scripts/final_evaluation.py", action, "--output-dir", str(output_dir)])


def freeze(output_dir):
    paths = input_paths()
    files = {name: {"path": str(path), "sha256": sha256(path)} for name, path in paths.items()}
    config = read_json(paths["validation_config"])
    summary = read_json(paths["split_summary"])["splits"]
    baseline = read_json(paths["baseline_validation"])
    validation = read_json(paths["validation_metrics"])
    if (config["partition"] != "validation" or config["smoke"] or validation["smoke"]
            or config["variants"] != list(VARIANTS) or baseline["inputs"] != config["inputs"]["split"]):
        raise ValueError("Need the completed validation run and aligned baselines")
    for name in ("train", "validation", "manifest", "text", "poster", "baseline_validation"):
        expected = (config["inputs"]["split"][f"{name}_sha256"] if name in {"train", "validation"}
                    else config["inputs"]["manifest_sha256"] if name == "manifest"
                    else config["inputs"]["saved_baselines" if name == "baseline_validation" else name]["sha256"])
        if files[name]["sha256"] != expected:
            raise ValueError(f"{name} diverges from validation inputs")
    if NEIGHBOURS != baseline["settings"]["knn_neighbours"] or TOP_N != baseline["settings"]["top_n"]:
        raise ValueError("Ranking settings diverge from validation")

    train, catalog, history, popularity, users, movies = train_inputs(paths)
    test = read_ratings(paths["test"])
    train_cutoff, validation_cutoff = summary["train_cutoff"], summary["validation_cutoff"]
    if (train_cutoff != config["inputs"]["split"]["train_cutoff"]
            or validation_cutoff != config["inputs"]["split"]["validation_cutoff"]
            or len(test) != summary["partitions"]["test"]["events"]
            or len(train) != summary["partitions"]["train"]["events"]
            or any(t > train_cutoff for _, _, _, t in train)
            or any(t <= validation_cutoff for _, _, _, t in test)):
        raise ValueError("Saved test or training timestamps disagree with the temporal split")
    heldout = {(u, m) for u, m, _, _ in test}
    _, _, negative_test_pairs = load_graph(paths["edges"], config, users, movies, history, heldout)
    arrays = feature_arrays(paths, catalog, movies)
    # Mask selection uses candidate membership only, so all ratings are ignored here.
    cases, _ = evaluation_cases([(u, m, 0, t) for u, m, _, t in test], history, popularity)
    _, mask = stress_plan(arrays, cases, movies, seed=TEST_MASK_SEED)
    if mask["seed"] == MASK_SEED or mask["seed"] == read_json(paths["validation_mask"])["seed"]:
        raise ValueError("Test mask must use a separate seed")
    checkpoints = {name: {key: validation["models"][name][key] for key in
                          ("best_epoch", "input_width", "trainable_parameters")} for name in VARIANTS}
    for name, expected in checkpoints.items():
        load_model(paths[f"checkpoint_{name}"], name, expected, users, movies)
    if UNKNOWN_USER in history:
        raise ValueError("Configured fallback example is a known user")

    record = {
        "partition": "test", "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "freeze_command": recorded_command("freeze", output_dir), "score_command": recorded_command("score", output_dir),
        "files": files, "graphsage_validation_config": config, "checkpoints": checkpoints,
        "candidate_lists_sha256": candidate_hash(cases), "top_n": TOP_N, "knn_neighbours": NEIGHBOURS,
        "edge_policy": "Seeded shuffle of sorted pre-cutoff pairs. First floor(20%) are supervision, the rest are message-passing edges. Sample one distinct movie from the training catalog per positive of each user, excluding the user's observed pairs. The saved union is the fixed evaluation snapshot.",
        "negative_pairs_later_observed_in_test": negative_test_pairs, "test_stress_mask": mask,
        "ranking_example_policy": "First two test users by ID with primary relevance, using observed multimodal rankings.",
        "inference": {"model": DEMO_MODEL, "known_user_id": users[0], "unknown_user_id": UNKNOWN_USER},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    write_once(output_dir / "frozen_run.json", record)
    print(f"Froze inputs, selected checkpoints and mask in {output_dir / 'frozen_run.json'}")


def load_model(path, name, expected, users, movies):
    checkpoint = torch.load(path, map_location=DEVICE, weights_only=True)
    if (checkpoint["variant"] != name or checkpoint["epoch"] != expected["best_epoch"]
            or checkpoint["input_width"] != expected["input_width"]
            or checkpoint["user_ids"] != users or checkpoint["movie_ids"] != movies):
        raise ValueError(f"Checkpoint identity differs from validation: {path}")
    model = GraphSAGE(len(users), expected["input_width"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()


def movie_rows(ranking, catalog, relevant=()):
    return [{"rank": rank, "movieId": movie, "title": catalog[movie]["title"],
             "primary_relevant": movie in relevant} for rank, movie in enumerate(ranking, 1)]


def recommend(user, model, features, graph, upos, movies, history, popularity, catalog):
    if user in history:
        candidates = set(movies) - history[user]
        ranking = candidate_rankings(model, features, graph, {user: {"candidates": candidates}}, upos, movies)[user]
        method = DEMO_MODEL
    else:
        ranking = rank_candidates(set(movies), popularity)
        method = "training_popularity"
    return {"userId": user, "method": method, "training_history_movies": len(history.get(user, ())),
            "top_10": [{"rank": rank, "movieId": movie, "title": catalog[movie]["title"]}
                       for rank, movie in enumerate(ranking, 1)]}


def saved_record(output_dir):
    record = read_json(output_dir / "frozen_run.json")
    return record, {name: Path(value["path"]) for name, value in record["files"].items()}


def table_values(values):
    return {key: "unavailable" if value is None else value for key, value in values.items()}


def score(output_dir):
    record, paths = saved_record(output_dir)
    verify_files(record)
    _, catalog, history, popularity, users, movies = train_inputs(paths)
    test = read_ratings(paths["test"])
    cases, coverage = evaluation_cases(test, history, popularity)
    coverage = {key.replace("validation_", "test_", 1): value for key, value in coverage.items()}
    if candidate_hash(cases) != record["candidate_lists_sha256"]:
        raise ValueError("Test candidates differ from the frozen record")
    graph, upos, _ = load_graph(paths["edges"], record["graphsage_validation_config"], users, movies, history,
                                 {(u, m) for u, m, _, _ in test})
    arrays = feature_arrays(paths, catalog, movies)
    mask = record["test_stress_mask"]
    indices = {movie: i for i, movie in enumerate(movies)}
    masked = [indices[movie] for movie in mask["masked_movie_ids"]]
    write_once(output_dir / "score_started.json", {"command": record["score_command"],
                                                   "frozen_sha256": sha256(output_dir / "frozen_run.json"),
                                                   "started_at_utc": datetime.now(timezone.utc).isoformat()})

    neighbours = item_neighbours(history, record["knn_neighbours"]) if cases else {}
    rankings = {
        "popularity": {u: rank_candidates(case["candidates"], popularity) for u, case in cases.items()},
        "item_item_knn": {u: rank_candidates(case["candidates"], knn_scores(history[u], neighbours))
                          for u, case in cases.items()},
    }
    for name, expected in record["checkpoints"].items():
        model = load_model(paths[f"checkpoint_{name}"], name, expected, users, movies)
        features = modality_features(name, arrays, len(movies), DEVICE)
        rankings[name] = candidate_rankings(model, features, graph, cases, upos, movies)
        if name == DEMO_MODEL:
            demo_model, demo_features = model, features
    metrics = {name: evaluate(cases, values) for name, values in rankings.items()}
    stress = stress_test(demo_model, arrays, DEVICE, graph, cases, upos, movies, rankings[DEMO_MODEL], masked, mask)
    examples = []
    for user in [u for u in sorted(cases) if cases[u]["relevance"]["primary"]][:2]:
        relevant = cases[user]["relevance"]["primary"]
        examples.append({"userId": user, "candidates": len(cases[user]["candidates"]),
                         "primary_relevant_movie_ids": sorted(relevant),
                         "top_10": movie_rows(rankings[DEMO_MODEL][user], catalog, relevant)})
    by_id = record["inference"]
    inference = [recommend(by_id[key], demo_model, demo_features, graph, upos, movies, history, popularity, catalog)
                 for key in ("known_user_id", "unknown_user_id")]

    write_json(output_dir / "test_rankings.json", rankings)
    write_json(output_dir / "test_stress.json", stress)
    write_json(output_dir / "ranking_examples.json", {"held_out_multimodal": examples, "local_inference": inference})
    fields = ("users", "relevant_pairs", "distinct_relevant_movies", "recall_at_10", "ndcg_at_10")
    write_csv(output_dir / "test_table.csv", ("model", "slice", *fields),
              [dict(model=name, slice=cohort, **table_values(values))
               for name, model in metrics.items() for cohort, values in model.items()])
    write_csv(output_dir / "stress_table.csv", ("condition", "slice", *fields, "delta_recall_at_10", "delta_ndcg_at_10",
                                               "mean_top_10_overlap", "overlap_users"),
              [dict(condition=name, slice=cohort, **table_values(values),
                    **table_values({f"delta_{metric}": delta for metric, delta in condition["delta_from_observed"][cohort].items()}),
                    mean_top_10_overlap=table_values(condition)["mean_top_10_overlap"], overlap_users=stress["overlap_users"])
               for name, condition in stress["conditions"].items() for cohort, values in condition["metrics"].items()])
    write_once(output_dir / "test_metrics.json", {"partition": "test", "coverage": coverage, "models": metrics,
                                                  "checkpoints": record["checkpoints"]})
    print(f"Wrote held-out scores, stress results and ranking examples to {output_dir}")


def infer(output_dir, user):
    record, paths = saved_record(output_dir)
    verify_files(record, ("train", "manifest"))
    _, catalog, history, popularity, users, movies = train_inputs(paths)
    model = features = graph = upos = None
    if user in history:
        verify_files(record, ("poster", "text", "edges", f"checkpoint_{DEMO_MODEL}"))
        graph, upos, _ = load_graph(paths["edges"], record["graphsage_validation_config"], users, movies, history)
        model = load_model(paths[f"checkpoint_{DEMO_MODEL}"], DEMO_MODEL, record["checkpoints"][DEMO_MODEL], users, movies)
        features = modality_features(DEMO_MODEL, feature_arrays(paths, catalog, movies), len(movies), DEVICE)
    print(json.dumps(recommend(user, model, features, graph, upos, movies, history, popularity, catalog), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "score", "infer"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/graphsage/test"))
    parser.add_argument("--user-id", type=int)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.action == "freeze":
        freeze(args.output_dir)
    elif args.action == "score":
        score(args.output_dir)
    elif args.user_id is None:
        parser.error("infer requires --user-id")
    else:
        infer(args.output_dir, args.user_id)


if __name__ == "__main__":
    main()
