"""Build the Latest Small movie manifest and chronological rating splits."""

import argparse
import csv
import io
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from stat import S_ISDIR
from zipfile import BadZipFile, ZipFile


MOVIE_FIELDS = ("movieId", "title", "genres")
LINK_FIELDS = ("movieId", "imdbId", "tmdbId")
CONTENT_FIELDS = ("movieId", "tmdbId", "overview", "poster_file")
RATING_FIELDS = ("userId", "movieId", "rating", "timestamp")
MANIFEST_FIELDS = MOVIE_FIELDS + (
    "imdbId", "tmdbId", "overview", "poster_file", "poster_path", "has_plot", "has_poster",
)
CSV_INPUTS = {
    "movies": ("ml-latest-small/movies.csv", MOVIE_FIELDS),
    "links": ("ml-latest-small/links.csv", LINK_FIELDS),
    "content": ("ml_small_metadata_full.csv", CONTENT_FIELDS),
    "ratings": ("ml-latest-small/ratings.csv", RATING_FIELDS),
}


def read_csv(data_dir, archive_path, relative_path, required_fields):
    def read_rows(source, location):
        reader = csv.DictReader(source, strict=True)
        missing = set(required_fields) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{location}: missing columns {', '.join(sorted(missing))}")
        if len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"{location}: duplicate column names")
        rows = []
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{location}: invalid field count at line {reader.line_num}")
            rows.append({field: row[field] for field in required_fields})
        return rows, location

    local_path = data_dir / relative_path
    try:
        source = local_path.open(encoding="utf-8-sig", newline="")
    except FileNotFoundError as error:
        member = f"datasets/{relative_path}"
        location = f"{archive_path}!/{member}"
        try:
            with ZipFile(archive_path) as archive, archive.open(member) as raw:
                with io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as source:
                    return read_rows(source, location)
        except (OSError, KeyError, BadZipFile, csv.Error, UnicodeError) as archive_error:
            raise ValueError(f"{error}; {location}: {archive_error}") from archive_error
    with source:
        try:
            return read_rows(source, str(local_path))
        except (csv.Error, UnicodeError) as error:
            raise ValueError(f"{local_path}: {error}") from error


def index_movies(rows, location):
    by_id = {}
    for row in rows:
        try:
            movie_id = int(row["movieId"])
            tmdb_id = int(row["tmdbId"]) if row.get("tmdbId", "").strip() else None
        except ValueError as error:
            raise ValueError(f"{location}: invalid movieId or tmdbId in {row['movieId']!r}") from error
        if movie_id <= 0 or (tmdb_id is not None and tmdb_id <= 0):
            raise ValueError(f"{location}: nonpositive ID for movieId {movie_id}")
        if movie_id in by_id:
            previous_tmdb = by_id[movie_id].get("tmdbId")
            detail = f" (conflicting tmdbId values {previous_tmdb} and {tmdb_id})" if previous_tmdb != tmdb_id else ""
            raise ValueError(f"{location}: duplicate movieId {movie_id}{detail}")
        by_id[movie_id] = dict(row, tmdbId=tmdb_id) if "tmdbId" in row else row
    return by_id


def build_manifest(movies, links, content, data_dir):
    for movie_id in links.keys() & content.keys():
        linked_id = links[movie_id]["tmdbId"]
        content_id = content[movie_id]["tmdbId"]
        if linked_id is not None and content_id is not None and linked_id != content_id:
            raise ValueError(f"movieId {movie_id}: links tmdbId {linked_id} conflicts with content tmdbId {content_id}")

    coverage = dict.fromkeys((
        "with_link_row", "with_content_row", "with_plot", "with_poster_reference",
        "with_resolved_poster", "unverified_poster_references", "missing_poster_files",
        "poster_decode_checks",
    ), 0)
    manifest = []
    for movie_id, movie in sorted(movies.items()):
        link = links.get(movie_id, {})
        metadata = content.get(movie_id, {})
        linked_id = link.get("tmdbId")
        content_id = metadata.get("tmdbId")
        overview = metadata.get("overview", "").strip()
        poster_file = metadata.get("poster_file", "").strip()
        poster_path = ""
        if poster_file:
            filename = Path(poster_file)
            # The poster filename encodes a TMDB ID shared by links and content.
            if (linked_id is None or linked_id != content_id or filename.name != poster_file
                    or filename.stem != str(linked_id)
                    or filename.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}):
                coverage["unverified_poster_references"] += 1
            else:
                relative_path = Path("posters") / filename
                if (data_dir / relative_path).is_file():
                    poster_path = relative_path.as_posix()
                else:
                    coverage["missing_poster_files"] += 1
        coverage["with_link_row"] += bool(link)
        coverage["with_content_row"] += bool(metadata)
        coverage["with_plot"] += bool(overview)
        coverage["with_poster_reference"] += bool(poster_file)
        coverage["with_resolved_poster"] += bool(poster_path)
        manifest.append(dict(
            movie, movieId=movie_id, imdbId=link.get("imdbId", ""),
            tmdbId=linked_id if linked_id is not None else content_id,
            overview=overview, poster_file=poster_file, poster_path=poster_path,
            has_plot=int(bool(overview)), has_poster=int(bool(poster_path)),
        ))
    return manifest, {"catalog_movies": len(manifest), **coverage}


def split_ratings(rows, catalog):
    events = []
    for row_number, row in enumerate(rows, start=2):
        try:
            pair = int(row["userId"]), int(row["movieId"])
            timestamp = int(row["timestamp"])
        except ValueError as error:
            raise ValueError(f"ratings record {row_number}: invalid userId, movieId, or timestamp") from error
        if min(pair) <= 0 or (catalog is not None and pair[1] not in catalog):
            raise ValueError(f"ratings record {row_number}: invalid user or unknown movie in pair {pair}")
        events.append((timestamp, pair, row))
    if not events:
        raise ValueError("ratings CSV has no events")

    events.sort(key=lambda event: event[0])
    count = len(events)
    train_cutoff, validation_cutoff = [events[(percent * count + 99) // 100 - 1][0] for percent in (80, 90)]
    partitions = {name: [] for name in ("train", "validation", "test")}
    for timestamp, pair, row in events:
        if timestamp <= train_cutoff:
            partitions["train"].append((pair, row))
        elif timestamp <= validation_cutoff:
            partitions["validation"].append((pair, row))
        else:
            partitions["test"].append((pair, row))

    pair_counts = {name: Counter(pair for pair, _ in part) for name, part in partitions.items()}
    all_pairs = pair_counts["train"] + pair_counts["validation"] + pair_counts["test"]
    train_pairs = pair_counts["train"].keys()
    summary = {
        "input_events": count,
        "catalog_membership_checked": catalog is not None,
        "cutoff_method": "Nearest rank: timestamp at 1-based rank ceil(percentile * event count)",
        "train_cutoff": train_cutoff,
        "validation_cutoff": validation_cutoff,
        "train_cutoff_utc": datetime.fromtimestamp(train_cutoff, timezone.utc).isoformat(),
        "validation_cutoff_utc": datetime.fromtimestamp(validation_cutoff, timezone.utc).isoformat(),
        "boundary_rule": "train: t <= train_cutoff; validation: train_cutoff < t <= validation_cutoff; test: t > validation_cutoff",
        "repeated_pairs": sum(total > 1 for total in all_pairs.values()),
        "events_beyond_first_per_pair": count - len(all_pairs),
        "ranking_eligibility": "Keep every raw event. Exclude held-out pairs seen in training from ranking relevance regardless of their earlier rating. Validation does not update test history.",
        "partitions": {},
    }
    for name, part in partitions.items():
        counts = pair_counts[name]
        partition_summary = {
            "events": len(part),
            "unique_pairs": len(counts),
            "repeated_pairs": sum(total > 1 for total in counts.values()),
            "events_beyond_first_per_pair": len(part) - len(counts),
            "first_timestamp": int(part[0][1]["timestamp"]) if part else None,
            "last_timestamp": int(part[-1][1]["timestamp"]) if part else None,
        }
        if name != "train":
            overlap = counts.keys() & train_pairs
            partition_summary["pairs_seen_in_train"] = len(overlap)
            partition_summary["events_for_pairs_seen_in_train"] = sum(counts[pair] for pair in overlap)
        summary["partitions"][name] = partition_summary
    return {name: [row for _, row in part] for name, part in partitions.items()}, summary


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Extracted datasets directory, including posters/")
    parser.add_argument("--archive", type=Path, required=True, help="ZIP fallback for missing CSVs")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for the manifest, splits, and summary")
    args = parser.parse_args()
    inputs = {}
    summary = {"sources": {}, "issues": []}
    for name, (relative_path, fields) in CSV_INPUTS.items():
        try:
            rows, location = read_csv(args.data_dir, args.archive, relative_path, fields)
            summary["sources"][name] = location
            inputs[name] = rows if name == "ratings" else index_movies(rows, location)
        except (OSError, ValueError) as error:
            summary["issues"].append(str(error))

    poster_dir = args.data_dir / "posters"
    summary["sources"]["posters"] = str(poster_dir)
    try:
        if not S_ISDIR(poster_dir.stat().st_mode):
            summary["issues"].append(f"{poster_dir}: expected a directory")
    except OSError as error:
        summary["issues"].append(str(error))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if all(name in inputs for name in ("movies", "links", "content")):
        try:
            manifest, coverage = build_manifest(inputs["movies"], inputs["links"], inputs["content"], args.data_dir)
            write_csv(args.output_dir / "movie_manifest.csv", MANIFEST_FIELDS, manifest)
            summary["manifest"] = coverage
        except (OSError, ValueError) as error:
            summary["issues"].append(f"Manifest: {error}")
    if "ratings" in inputs:
        try:
            partitions, split_summary = split_ratings(inputs["ratings"], inputs.get("movies"))
            for name, rows in partitions.items():
                write_csv(args.output_dir / f"{name}.csv", RATING_FIELDS, rows)
            summary["splits"] = split_summary
        except (OSError, ValueError, OverflowError) as error:
            summary["issues"].append(f"Splits: {error}")

    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if summary["issues"]:
        parser.exit(1, "\n".join(summary["issues"]) + "\n")
    print(f"Wrote manifest, splits, and summary to {args.output_dir}")


if __name__ == "__main__":
    main()
