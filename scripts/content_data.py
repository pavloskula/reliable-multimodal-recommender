"""Audit and split the content encoder catalog by movie and TMDB identity."""

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

SEED = 42
THRESHOLDS = [value / 100 for value in range(5, 100, 5)]
PARTITIONS = ("train", "validation", "catalog")
SPLIT_FIELDS = ("movieId", "tmdbId", "partition", "reason")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_movies(path, manifest=False):
    fields = {"movieId", "tmdbId", "genres", "overview", "poster_file"}
    if manifest:
        fields.add("poster_path")
    movies = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        missing = fields - set(reader.fieldnames or ())
        if missing or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"{path}: missing columns {sorted(missing)} or duplicate headers")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path}: malformed CSV row at line {reader.line_num}")
            movie_id = int(row["movieId"])
            tmdb_id = int(row["tmdbId"]) if row["tmdbId"].strip() else None
            if movie_id <= 0 or (tmdb_id is not None and tmdb_id <= 0) or movie_id in movies:
                raise ValueError(f"{path}: invalid or duplicate ID at movieId {movie_id}")
            movies[movie_id] = dict(
                row, movieId=movie_id, tmdbId=tmdb_id, overview=row["overview"].strip(),
                genres=sorted({label.strip() for label in row["genres"].split("|")
                               if label.strip() not in {"", "(no genres listed)"}}),
            )
    return dict(sorted(movies.items()))


def encoder_split(metadata, catalog, seed):
    catalog_tmdb = {row["tmdbId"] for row in catalog.values()} - {None}
    mapped_catalog_tmdb = {metadata[movie_id]["tmdbId"] for movie_id in metadata.keys() & catalog.keys()} - {None}
    groups = defaultdict(list)
    assigned = {}
    exclusion_counts = Counter()
    for movie_id, row in metadata.items():
        tmdb_id = row["tmdbId"]
        reasons = []
        if movie_id in catalog:
            reasons.append("catalog_movie_id")
        if tmdb_id in catalog_tmdb:
            reasons.append("catalog_tmdb_id")
        elif tmdb_id in mapped_catalog_tmdb:
            reasons.append("tmdb_id_via_catalog_movie_id")
        if not row["genres"]:
            reasons.append("no_genre_labels")
        if reasons:
            assigned[movie_id] = ("excluded", "|".join(reasons))
            exclusion_counts.update(reasons)
        else:
            key = ("tmdb", tmdb_id) if tmdb_id is not None else ("movie", movie_id)
            groups[key].append(movie_id)

    group_keys = sorted(groups)
    if len(group_keys) < 2:
        raise ValueError("Need at least two eligible movie groups for the genre split")
    random.Random(seed).shuffle(group_keys)
    validation_size = max(1, len(groups) // 5)
    validation_groups = set(group_keys[:validation_size])
    counts = Counter()
    genre_counts = {partition: Counter() for partition in ("train", "validation")}
    for group, movie_ids in groups.items():
        partition = "validation" if group in validation_groups else "train"
        for movie_id in movie_ids:
            assigned[movie_id] = (partition, "")
            genre_counts[partition].update(metadata[movie_id]["genres"])
        counts[partition] += len(movie_ids)

    split = [dict(movieId=movie_id, tmdbId=row["tmdbId"], partition=assigned[movie_id][0],
                  reason=assigned[movie_id][1]) for movie_id, row in metadata.items()]
    known_catalog_groups = defaultdict(list)
    for movie_id, row in catalog.items():
        if row["tmdbId"] is not None:
            known_catalog_groups[row["tmdbId"]].append(movie_id)
    report = {
        "seed": seed,
        "split_rule": "Shuffle sorted content groups with the seed. Use floor(20% of groups), at least one, for validation.",
        "encoder_source_movies": len(metadata),
        "catalog_movies": len(catalog),
        "catalog_shared_tmdb_ids": {tmdb: ids for tmdb, ids in known_catalog_groups.items() if len(ids) > 1},
        "catalog_unknown_tmdb_ids": sum(row["tmdbId"] is None for row in catalog.values()),
        "split_counts": {"train": counts["train"], "validation": counts["validation"],
                         "excluded": len(metadata) - sum(counts.values())},
        "exclusion_reasons": {key: exclusion_counts[key] for key in
                              ("catalog_movie_id", "catalog_tmdb_id", "tmdb_id_via_catalog_movie_id", "no_genre_labels")},
        "genre_group_counts": {"train": len(groups) - validation_size, "validation": validation_size,
                               "shared_tmdb_groups": sum(len(ids) > 1 for ids in groups.values())},
        "genres": sorted(genre_counts["train"]),
        "genre_support": {partition: dict(sorted(support.items())) for partition, support in genre_counts.items()},
    }
    return split, report


def branch_arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="Run on small subsets and mark outputs as smoke artifacts")
    return parser


def load_partitions(args):
    audit = json.loads((args.audit_dir / "audit.json").read_text(encoding="utf-8"))
    split_path = args.audit_dir / "genre_split.csv"
    hashes = {"metadata": sha256(args.metadata), "manifest": sha256(args.manifest),
              "genre_split": sha256(split_path)}
    if hashes != audit["sha256"]:
        raise ValueError("Encoder metadata, manifest, or genre split differs from the saved audit")
    metadata = read_movies(args.metadata)
    catalog = read_movies(args.manifest, manifest=True)
    partitions = {partition: [] for partition in PARTITIONS}
    with split_path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            if row["partition"] != "excluded":
                partitions[row["partition"]].append(metadata[int(row["movieId"])])
    partitions["catalog"] = list(catalog.values())
    if args.smoke:
        limits = {"train": 96, "validation": 32, "catalog": 32}
        partitions = {name: rows[:limits[name]] for name, rows in partitions.items()}
    return partitions, audit


def label_matrix(rows, genres):
    import numpy as np

    return np.array([[genre in row["genres"] for genre in genres] for row in rows], dtype=bool)


def validation_metrics(train_rows, validation_rows, genres, probabilities):
    import numpy as np
    from sklearn.metrics import f1_score

    if not train_rows or not validation_rows:
        raise ValueError("Both training and validation need at least one movie with usable content")
    if probabilities.shape != (len(validation_rows), len(genres)) or not np.isfinite(probabilities).all():
        raise ValueError("Invalid validation probability matrix")
    labels = label_matrix(validation_rows, genres)
    train_support = Counter(genre for row in train_rows for genre in row["genres"])
    validation_support = Counter(genre for row in validation_rows for genre in row["genres"])
    scores = [(float(f1_score(labels, probabilities >= value, average="macro", zero_division=0)), value)
              for value in THRESHOLDS]
    macro_f1, threshold = max(scores, key=lambda score: (score[0], -abs(round(score[1] - 0.5, 2)), -score[1]))
    predictions = probabilities >= threshold
    errors = np.count_nonzero(labels != predictions, axis=1)
    worst = int(errors.argmax())
    example = None
    if errors[worst]:
        example = {"movieId": validation_rows[worst]["movieId"], "expected": validation_rows[worst]["genres"],
                   "predicted": [genre for genre, present in zip(genres, predictions[worst]) if present]}
    return {
        "threshold": threshold,
        "macro_f1": macro_f1,
        "micro_f1": float(f1_score(labels, predictions, average="micro", zero_division=0)),
        "train_movies": len(train_rows),
        "validation_movies": len(validation_rows),
        "validation_label_assignments": sum(validation_support.values()),
        "validation_label_assignments_outside_training_schema": sum(validation_support[g] for g in validation_support if g not in genres),
        "genre_support": {g: {"train": train_support[g], "validation": validation_support[g]} for g in genres},
        "failure_example": example,
    }


def export_features(path, catalog, feature_rows, vectors, dimensions):
    import numpy as np

    movie_ids = np.array([row["movieId"] for row in catalog], dtype=np.int64)
    positions = {movie_id: index for index, movie_id in enumerate(movie_ids)}
    feature_ids = [row["movieId"] for row in feature_rows]
    if len(positions) != len(movie_ids) or len(set(feature_ids)) != len(feature_ids):
        raise ValueError("Duplicate movie ID in the catalog or features")
    if not positions.keys() >= set(feature_ids):
        raise ValueError("Feature IDs fall outside the recommender catalog")
    if vectors.shape != (len(feature_ids), dimensions) or not np.isfinite(vectors).all():
        raise ValueError("Feature vectors have an incorrect shape or non-finite values")
    available = np.zeros(len(movie_ids), dtype=bool)
    features = np.zeros((len(movie_ids), dimensions), dtype=np.float32)
    indices = [positions[movie_id] for movie_id in feature_ids]
    available[indices] = True
    features[indices] = vectors
    np.savez_compressed(path, movie_ids=movie_ids, features=features, available=available)
    return {"catalog_movies": len(movie_ids), "available": len(feature_ids),
            "missing": len(movie_ids) - len(feature_ids), "dimensions": dimensions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    split, report = encoder_split(read_movies(args.metadata), read_movies(args.manifest, manifest=True), args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    split_path = args.output_dir / "genre_split.csv"
    write_csv(split_path, SPLIT_FIELDS, split)
    report["sha256"] = {"metadata": sha256(args.metadata), "manifest": sha256(args.manifest),
                        "genre_split": sha256(split_path)}
    write_json(args.output_dir / "audit.json", report)
    print(f"Wrote {split_path} and {args.output_dir / 'audit.json'}")


if __name__ == "__main__":
    main()
