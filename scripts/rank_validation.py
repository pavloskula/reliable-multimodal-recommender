"""Run the interaction-only ranking baselines on the saved validation split."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from heapq import nsmallest
from pathlib import Path


TOP_N = 10
NEIGHBOURS = 50


def read_ratings(path):
    with path.open(encoding="utf-8", newline="") as source:
        return [
            (int(row["userId"]), int(row["movieId"]), float(row["rating"]), int(row["timestamp"]))
            for row in csv.DictReader(source)
        ]


def training_history(train):
    history = defaultdict(set)
    popularity = Counter()
    for user, movie, _, _ in train:
        history[user].add(movie)
        popularity[movie] += 1
    return history, popularity


def evaluation_cases(validation, history, popularity):
    catalog = set(popularity)
    sparse_movies = {movie for movie, count in popularity.items() if 1 <= count <= 5}
    eligible = defaultdict(list)
    excluded = {reason: [] for reason in ("unseen_user", "unseen_movie", "rated_in_train")}
    for user, movie, rating, _ in validation:
        if user not in history:
            excluded["unseen_user"].append((user, movie))
        elif movie not in catalog:
            excluded["unseen_movie"].append((user, movie))
        elif movie in history[user]:
            excluded["rated_in_train"].append((user, movie))
        else:
            eligible[user].append((movie, rating))

    cases = {}
    for user, ratings in sorted(eligible.items()):
        primary = {movie for movie, rating in ratings if rating >= 4}
        cases[user] = {
            "candidates": catalog - history[user],
            "relevance": {
                "primary": primary,
                "secondary": {movie for movie, _ in ratings},
                "sparse": primary & sparse_movies,
            },
        }

    exclusions = {
        reason: {
            "events": len(pairs),
            "user_movie_pairs": len(set(pairs)),
            "users": len({user for user, _ in pairs}),
            "movies": len({movie for _, movie in pairs}),
        }
        for reason, pairs in excluded.items()
    }
    candidate_counts = [len(case["candidates"]) for case in cases.values()]
    coverage = {
        "validation_events": len(validation),
        "validation_users": len({user for user, _, _, _ in validation}),
        "training_catalog_movies": len(catalog),
        "sparse_training_movies": len(sparse_movies),
        "eligible_events": sum(map(len, eligible.values())),
        "eligible_users": len(cases),
        "excluded_events": sum(group["events"] for group in exclusions.values()),
        "excluded_events_by_reason": exclusions,
        "candidate_count_min": min(candidate_counts, default=0),
        "candidate_count_max": max(candidate_counts, default=0),
    }
    coverage["excluded_users_no_eligible_events"] = coverage["validation_users"] - len(cases)
    return cases, coverage


def item_neighbours(history, k):
    users_by_movie = defaultdict(set)
    for user, movies in history.items():
        for movie in movies:
            users_by_movie[movie].add(user)

    neighbours = {}
    for movie, users in users_by_movie.items():
        shared_users = Counter()
        for user in users:
            shared_users.update(history[user])
        del shared_users[movie]
        similarities = (
            (other, math.sqrt(common ** 2 / (len(users) * len(users_by_movie[other]))))
            for other, common in shared_users.items()
        )
        neighbours[movie] = nsmallest(k, similarities, key=lambda pair: (-pair[1], pair[0]))
    return neighbours


def knn_scores(rated_movies, neighbours):
    terms_by_movie = defaultdict(list)
    for movie in sorted(rated_movies):
        for neighbour, similarity in neighbours[movie]:
            terms_by_movie[neighbour].append(similarity)
    return {movie: math.fsum(terms) for movie, terms in terms_by_movie.items()}


def rank_candidates(candidates, scores):
    return nsmallest(TOP_N, candidates, key=lambda movie: (-scores.get(movie, 0), movie))


def evaluate(cases, rankings):
    discounts = [1 / math.log2(rank + 2) for rank in range(TOP_N)]
    for user, case in cases.items():
        ranking = rankings[user]
        candidates = case["candidates"]
        if len(ranking) != min(TOP_N, len(candidates)) or len(set(ranking)) != len(ranking) or not candidates.issuperset(ranking):
            raise ValueError(f"Invalid top-{TOP_N} ranking for user {user}")

    result = {}
    for slice_name in ("primary", "secondary", "sparse"):
        recalls, ndcgs = [], []
        relevant_pairs = 0
        relevant_movies = set()
        for user, case in cases.items():
            relevant = case["relevance"][slice_name]
            if not relevant:
                continue
            hit_ranks = [rank for rank, movie in enumerate(rankings[user]) if movie in relevant]
            recalls.append(len(hit_ranks) / len(relevant))
            if slice_name != "sparse":
                ideal = math.fsum(discounts[:len(relevant)])
                ndcgs.append(math.fsum(discounts[rank] for rank in hit_ranks) / ideal)
            relevant_pairs += len(relevant)
            relevant_movies.update(relevant)
        result[slice_name] = {
            "users": len(recalls),
            "relevant_pairs": relevant_pairs,
            "distinct_relevant_movies": len(relevant_movies),
            "recall_at_10": math.fsum(recalls) / len(recalls) if recalls else None,
        }
        if slice_name != "sparse":
            result[slice_name]["ndcg_at_10"] = math.fsum(ndcgs) / len(ndcgs) if ndcgs else None
    return result


def run_benchmark(split_dir):
    train_path = split_dir / "train.csv"
    validation_path = split_dir / "validation.csv"
    train = read_ratings(train_path)
    validation = read_ratings(validation_path)
    split = json.loads((split_dir / "summary.json").read_text(encoding="utf-8"))["splits"]
    train_cutoff, validation_cutoff = split["train_cutoff"], split["validation_cutoff"]
    if (len(train) != split["partitions"]["train"]["events"]
            or len(validation) != split["partitions"]["validation"]["events"]
            or any(t > train_cutoff for _, _, _, t in train)
            or any(not train_cutoff < t <= validation_cutoff for _, _, _, t in validation)):
        raise ValueError("Training or validation ratings disagree with the saved temporal split")

    history, popularity = training_history(train)
    cases, coverage = evaluation_cases(validation, history, popularity)
    neighbours = item_neighbours(history, NEIGHBOURS)
    popularity_ranks = {user: rank_candidates(case["candidates"], popularity) for user, case in cases.items()}
    knn_ranks = {
        user: rank_candidates(case["candidates"], knn_scores(history[user], neighbours))
        for user, case in cases.items()
    }
    return {
        "partition": "validation",
        "inputs": {
            "train_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
            "validation_sha256": hashlib.sha256(validation_path.read_bytes()).hexdigest(),
            "train_cutoff": train_cutoff,
            "validation_cutoff": validation_cutoff,
        },
        "settings": {
            "top_n": TOP_N,
            "knn_neighbours": NEIGHBOURS,
            "knn_rule": "Sum binary cosine similarities from each history movie's top k positive non-self neighbours; unscored candidates have score zero",
            "tie_break": "ascending numeric movieId for neighbours and final ranks",
            "exclusion_order": ["unseen_user", "unseen_movie", "rated_in_train"],
        },
        "coverage": coverage,
        "models": {
            "popularity": evaluate(cases, popularity_ranks),
            "item_item_knn": evaluate(cases, knn_ranks),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = run_benchmark(args.split_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "validation_metrics.json"
    metrics_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {metrics_path}")


if __name__ == "__main__":
    main()
