"""Run the fixed heterogeneous GraphSAGE benchmark on validation."""

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from content_data import sha256, write_json
from rank_validation import TOP_N, evaluate, evaluation_cases, rank_candidates, read_ratings, training_history

VARIANTS = ("random", "poster", "plot", "multimodal")
SEED = 42
MASK_SEED = 43
HIDDEN = 64
EPOCHS = 25
SMOKE_EPOCHS = 2
LEARNING_RATE = 0.003
WEIGHT_DECAY = 0.0001


class GraphSAGE(nn.Module):
    def __init__(self, users, feature_width):
        super().__init__()
        self.user_input = nn.Embedding(users, HIDDEN)
        self.self_user = nn.ModuleList(nn.Linear(HIDDEN, HIDDEN) for _ in range(2))
        self.self_movie = nn.ModuleList(nn.Linear(HIDDEN, HIDDEN) for _ in range(2))
        self.from_movies = nn.ModuleList(nn.Linear(HIDDEN, HIDDEN, bias=False) for _ in range(2))
        self.from_users = nn.ModuleList(nn.Linear(HIDDEN, HIDDEN, bias=False) for _ in range(2))
        self.movie_input = nn.Linear(feature_width, HIDDEN)

    def encode(self, features, graph):
        to_users, to_movies = graph
        users, movies = self.user_input.weight, F.relu(self.movie_input(features))
        for layer in range(2):
            next_users = self.self_user[layer](users) + self.from_movies[layer](torch.sparse.mm(to_users, movies))
            next_movies = self.self_movie[layer](movies) + self.from_users[layer](torch.sparse.mm(to_movies, users))
            users, movies = (F.relu(next_users), F.relu(next_movies)) if layer == 0 else (next_users, next_movies)
        return users, movies


def load_catalog(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    catalog = {int(row["movieId"]): row for row in rows}
    if len(catalog) != 9742 or len(catalog) != len(rows):
        raise ValueError(f"{path}: expected 9,742 unique Latest Small movie IDs")
    return catalog


def open_features(path, catalog, width, flag):
    with np.load(path, allow_pickle=False) as archive:
        ids, features, available = (archive[name] for name in ("movie_ids", "features", "available"))
    size = len(catalog)
    if ids.dtype != np.int64 or ids.shape != (size,) or set(ids) != set(catalog):
        raise ValueError(f"{path}: movie IDs are missing, duplicated, or outside the manifest")
    if features.dtype != np.float32 or features.shape != (size, width) or not np.isfinite(features).all():
        raise ValueError(f"{path}: expected a finite float32 matrix of shape {(size, width)}")
    expected = np.array([catalog[movie][flag] == "1" for movie in ids])
    if (available.dtype != np.bool_ or available.shape != (size,) or not np.array_equal(available, expected)
            or np.any(features[~available])):
        raise ValueError(f"{path}: availability or missing feature rows disagree with the manifest")
    report = {"path": str(path), "sha256": sha256(path), "shape": list(features.shape),
              "available": int(available.sum()), "missing": int((~available).sum())}
    return (dict(zip(ids, features)), dict(zip(ids, available))), report


def run_inputs(args):
    catalog = load_catalog(args.split_dir / "movie_manifest.csv")
    train_path, validation_path = (args.split_dir / f"{name}.csv" for name in ("train", "validation"))
    train, validation = read_ratings(train_path), read_ratings(validation_path)
    summary = json.loads((args.split_dir / "summary.json").read_text())["splits"]
    baseline = json.loads(args.baselines.read_text())
    cutoff, validation_cutoff = summary["train_cutoff"], summary["validation_cutoff"]
    fingerprints = {"train_sha256": sha256(train_path), "validation_sha256": sha256(validation_path),
                    "train_cutoff": cutoff, "validation_cutoff": validation_cutoff}
    if (fingerprints != baseline["inputs"] or baseline["partition"] != "validation"
            or len(train) != summary["partitions"]["train"]["events"]
            or len(validation) != summary["partitions"]["validation"]["events"]
            or any(t > cutoff for _, _, _, t in train)
            or any(not cutoff < t <= validation_cutoff for _, _, _, t in validation)):
        raise ValueError("Train or validation input differs from the verified baseline split")
    history, popularity = training_history(train)
    users, movies = sorted(history), sorted(popularity)
    if not catalog.keys() >= set(movies):
        raise ValueError("Training catalog contains IDs outside the movie manifest")
    cases, coverage = evaluation_cases(validation, history, popularity)
    if coverage != baseline["coverage"]:
        raise ValueError("Candidate eligibility differs from the verified baseline evaluation")
    candidate_ids = {user: sorted(case["candidates"]) for user, case in cases.items()}
    support = evaluate(cases, {user: ids[:TOP_N] for user, ids in candidate_ids.items()})
    for model in baseline["models"].values():
        for name, result in support.items():
            if any(result[key] != model[name][key] for key in ("users", "relevant_pairs", "distinct_relevant_movies")):
                raise ValueError("Ranking relevance support differs from the verified baseline")
    candidate_hash = hashlib.sha256(json.dumps(candidate_ids, separators=(",", ":")).encode()).hexdigest()
    reports = {"split": fingerprints, "manifest_sha256": sha256(args.split_dir / "movie_manifest.csv"),
               "saved_baselines": {"path": str(args.baselines), "sha256": sha256(args.baselines)},
               "candidate_lists_sha256": candidate_hash,
               "test_pairs_seen_in_train_in_verified_split_summary": summary["partitions"]["test"]["pairs_seen_in_train"]}
    exports = {}
    for name, width, flag, variants in (("text", 128, "has_plot", {"plot", "multimodal"}),
                                        ("poster", 512, "has_poster", {"poster", "multimodal"})):
        if variants.intersection(args.variants):
            path = getattr(args, name)
            exports[name], reports[name] = open_features(path, catalog, width, flag)
    return users, movies, history, validation, cases, coverage, baseline["models"], exports, reports


def split_edges(history, movies, validation):
    observed = {(user, movie) for user, seen in history.items() for movie in seen}
    heldout = {(user, movie) for user, movie, _, _ in validation}
    shuffled = sorted(observed)
    rng = random.Random(SEED)
    rng.shuffle(shuffled)
    count = len(shuffled) // 5
    if not count:
        raise ValueError("Need at least five training pairs to form supervision")
    positives, message = sorted(shuffled[:count]), sorted(shuffled[count:])
    for user, required in Counter(user for user, _ in positives).items():
        if len(history[user]) + required > len(movies):
            raise ValueError(f"Not enough unobserved training movies for user {user}")
    negatives = []
    reserved = set()
    for user, _ in positives:
        while True:
            pair = user, rng.choice(movies)
            if pair[1] not in history[user] and pair not in reserved:
                reserved.add(pair)
                negatives.append(pair)
                break
    if observed & heldout or observed & set(negatives):
        raise ValueError("Validation pairs entered training edges or training negatives contain observed pairs")
    if set(message) & set(positives) or set(message) | set(positives) != observed:
        raise ValueError("Message-passing and supervised pairs do not partition training observations")
    return {"message_passing": message, "supervised_positive": positives,
            "supervised_negative": negatives, "validation_graph": sorted(observed)}


def mean_graph(pairs, user_positions, movie_positions, device):
    users = [user_positions[user] for user, _ in pairs]
    movies = [movie_positions[movie] for _, movie in pairs]
    sizes = len(user_positions), len(movie_positions)

    def adjacency(destinations, sources, shape):
        dest = torch.tensor(destinations, dtype=torch.long)
        weights = torch.bincount(dest, minlength=shape[0]).float()[dest].reciprocal()
        indices = torch.stack((dest, torch.tensor(sources, dtype=torch.long)))
        return torch.sparse_coo_tensor(indices, weights, shape).coalesce()

    forward = adjacency(movies, users, sizes[::-1])
    reverse = adjacency(users, movies, sizes)
    return reverse.to(device), forward.to(device)


def check_graph(graph, expected, users, movies, forbidden):
    if len(graph) != 2:
        raise ValueError("Graph must contain both adjacency directions")
    for adjacency, reversed_edge in zip(graph, (True, False)):
        row, col = adjacency.indices().cpu().tolist()
        actual = ({(users[r], movies[c]) for r, c in zip(row, col)} if reversed_edge
                  else {(users[c], movies[r]) for r, c in zip(row, col)})
        if actual != expected or actual & forbidden:
            raise ValueError("Directed adjacency has unexpected or held-out edges")


def candidate_rankings(model, features, graph, cases, users, movies):
    if not cases:
        return {}
    model.eval()
    with torch.inference_mode():
        user_vectors, movie_vectors = model.encode(features, graph)
        scores = (user_vectors[[users[user] for user in cases]] @ movie_vectors.T).cpu().numpy()
    return {user: rank_candidates(case["candidates"], dict(zip(movies, user_scores)))
            for (user, case), user_scores in zip(cases.items(), scores)}


def modality_features(variant, arrays, movie_count, device, masked=(), mask_poster=False, mask_plot=False, *, seed=SEED):
    if variant == "random":
        values = np.random.default_rng(seed).standard_normal((movie_count, 642), dtype=np.float32)
        return F.normalize(torch.from_numpy(values).to(device), dim=1)

    columns, flags = [], []
    for name, variants, mask in (("poster", {"poster", "multimodal"}, mask_poster),
                                 ("text", {"plot", "multimodal"}, mask_plot)):
        if variant in variants:
            values, available = arrays[name]
            keep = available.clone()
            if mask:
                keep[list(masked)] = False
            columns.append(values * keep[:, None])
            flags.append(keep[:, None].float())
    return torch.cat(columns + flags, dim=1)


def train_variant(variant, features, train_graph, validation_graph, positive, negative, cases,
                  users, movies, epochs, output, *, seed=SEED):
    torch.manual_seed(seed)
    model = GraphSAGE(len(users), features.shape[1]).to(features.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    pairs = torch.cat((positive, negative))
    labels = torch.cat((torch.ones(len(positive), device=features.device),
                        torch.zeros(len(negative), device=features.device)))
    best_recall, best_state = -1.0, None
    training = []
    training_seconds = 0.0
    for epoch in range(1, epochs + 1):
        started = perf_counter()
        model.train()
        optimizer.zero_grad()
        user_vectors, movie_vectors = model.encode(features, train_graph)
        scores = (user_vectors[pairs[:, 0]] * movie_vectors[pairs[:, 1]]).sum(dim=1) / math.sqrt(HIDDEN)
        loss = F.binary_cross_entropy_with_logits(scores, labels)
        loss.backward()
        optimizer.step()
        training_seconds += perf_counter() - started

        ranks = candidate_rankings(model, features, validation_graph, cases, users, movies)
        metrics = evaluate(cases, ranks)
        recall = metrics["primary"]["recall_at_10"]
        training.append({"epoch": epoch, "loss": float(loss.detach().cpu()), "primary_recall_at_10": recall})
        if recall > best_recall:
            best_recall, best_epoch, best_metrics, best_ranks = recall, epoch, metrics, ranks
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        print(f"{variant} epoch {epoch}/{epochs} loss {training[-1]['loss']:.5f} recall {recall:.5f}", flush=True)

    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "variant": variant, "movie_ids": movies, "user_ids": list(users),
                "epoch": best_epoch, "input_width": features.shape[1]}, output / f"{variant}.pt")
    result = {"input_width": features.shape[1], "trainable_parameters": sum(p.numel() for p in model.parameters()),
              "best_epoch": best_epoch, "metrics": best_metrics, "epoch_history": training,
              "training_seconds": training_seconds}
    write_json(output / f"{variant}_metrics.json", result)
    write_json(output / f"{variant}_rankings.json", best_ranks)
    return model, result, best_ranks


def stress_plan(arrays, cases, movies, seed=MASK_SEED):
    candidate_movies = set().union(*(case["candidates"] for case in cases.values()))
    both = (arrays["poster"][1] & arrays["text"][1]).cpu().tolist()
    eligible = [index for index, movie in enumerate(movies) if both[index] and movie in candidate_movies]
    masked = sorted(random.Random(seed).sample(eligible, len(eligible) // 4))
    return masked, {"seed": seed, "planned_mask_fraction": 0.25, "eligible_movies": len(eligible),
                    "masked_movies": len(masked), "masked_movie_ids": [movies[index] for index in masked]}


def stress_test(model, arrays, device, graph, cases, users, movies, observed, masked, plan):
    overlap_users = [user for user, case in cases.items() if len(case["candidates"]) >= TOP_N]
    report = {**plan,
              "overlap_users": len(overlap_users), "overlap_excluded_users": len(cases) - len(overlap_users),
              "conditions": {}}
    observed_metrics = evaluate(cases, observed)
    for condition, mask_poster, mask_plot in (("observed", False, False), ("missing_posters", True, False),
                                               ("missing_plots", False, True), ("both_missing", True, True)):
        features = modality_features("multimodal", arrays, len(movies), device, masked, mask_poster, mask_plot)
        ranks = candidate_rankings(model, features, graph, cases, users, movies)
        if condition == "observed" and ranks != observed:
            raise ValueError("Reloaded multimodal checkpoint did not reproduce observed rankings")
        metrics = evaluate(cases, ranks)
        deltas = {name: {metric: None if value is None else value - observed_metrics[name][metric]
                         for metric, value in values.items() if metric.endswith("_at_10")}
                  for name, values in metrics.items()}
        overlap = [len(set(ranks[user]) & set(observed[user])) / TOP_N for user in overlap_users]
        report["conditions"][condition] = {"metrics": metrics, "delta_from_observed": deltas,
                                           "mean_top_10_overlap": sum(overlap) / len(overlap) if overlap else None,
                                           "rankings": ranks}
    return report


def normalized_feature_arrays(exports, movies, device):
    return {name: (F.normalize(torch.from_numpy(np.stack([vectors[movie] for movie in movies])).to(device), dim=1),
                   torch.tensor([flags[movie] for movie in movies], dtype=torch.bool, device=device))
            for name, (vectors, flags) in exports.items()}


def run(args):
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    torch.set_num_threads(2)
    users, movies, history, validation, cases, coverage, baselines, exports, inputs = run_inputs(args)
    if not any(case["relevance"]["primary"] for case in cases.values()):
        raise ValueError("Need a supported primary validation metric for checkpoint selection")
    edges = split_edges(history, movies, validation)
    user_positions = {user: index for index, user in enumerate(users)}
    movie_positions = {movie: index for index, movie in enumerate(movies)}
    train_graph = mean_graph(edges["message_passing"], user_positions, movie_positions, args.device)
    validation_graph = mean_graph(edges["validation_graph"], user_positions, movie_positions, args.device)
    heldout = {(u, m) for u, m, _, _ in validation}
    check_graph(train_graph, set(edges["message_passing"]), users, movies,
                heldout | set(edges["supervised_positive"]) | set(edges["supervised_negative"]))
    check_graph(validation_graph, set(edges["validation_graph"]), users, movies, heldout)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    edge_arrays = {name: np.asarray(pairs, dtype="<i8") for name, pairs in edges.items()}
    np.savez_compressed(args.output_dir / "edges.npz", **edge_arrays)
    epochs = SMOKE_EPOCHS if args.smoke else EPOCHS
    config = {"partition": "validation", "smoke": args.smoke, "verify_only": args.verify_only, "variants": args.variants,
              "seed": SEED, "device": args.device, "torch_version": torch.__version__, "epochs": epochs,
              "hidden": HIDDEN, "layers": 2, "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
              "supervised_positive_fraction": 0.2, "checkpoint_rule": "Highest primary validation Recall@10, earliest on ties",
              "inputs": inputs, "coverage": coverage, "graph_users": len(users), "graph_movies": len(movies),
              "edge_counts": {name: len(pairs) for name, pairs in edges.items()},
              "edge_hashes": {name: hashlib.sha256(pairs.tobytes()).hexdigest() for name, pairs in edge_arrays.items()},
              "negative_pairs_later_observed_in_validation": len(heldout & set(edges["supervised_negative"])),
              "validation_forward_reverse_edges_checked": True}
    write_json(args.output_dir / "config.json", config)
    if args.verify_only:
        return

    def indices(name):
        return torch.tensor([(user_positions[u], movie_positions[m]) for u, m in edges[name]], device=args.device)

    positive, negative = indices("supervised_positive"), indices("supervised_negative")
    arrays = normalized_feature_arrays(exports, movies, args.device)
    if "multimodal" in args.variants:
        masked, plan = stress_plan(arrays, cases, movies)
        write_json(args.output_dir / "stress_mask.json", plan)
    results = {}
    for variant in args.variants:
        features = modality_features(variant, arrays, len(movies), args.device)
        model, results[variant], ranks = train_variant(variant, features, train_graph, validation_graph,
                                                      positive, negative, cases, user_positions, movies,
                                                      epochs, args.output_dir)
        if variant == "multimodal":
            stress = stress_test(model, arrays, args.device, validation_graph, cases, user_positions, movies, ranks, masked, plan)
            write_json(args.output_dir / "stress_test.json", stress)
    write_json(args.output_dir / "validation_metrics.json", {"smoke": args.smoke, "coverage": coverage,
                                                              "baselines": baselines, "models": results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, default=Path("outputs/latest-small"))
    parser.add_argument("--baselines", type=Path, default=Path("outputs/ranking/validation_metrics.json"))
    parser.add_argument("--text", type=Path, default=Path("outputs/content/text/features.npz"))
    parser.add_argument("--poster", type=Path, default=Path("outputs/content/poster/features.npz"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--smoke", action="store_true", help="Use two epochs per selected variant")
    parser.add_argument("--verify-only", action="store_true", help="Verify inputs and graph edges without training")
    args = parser.parse_args()
    if len(set(args.variants)) != len(args.variants):
        parser.error("--variants must be unique")
    run(args)


if __name__ == "__main__":
    main()
