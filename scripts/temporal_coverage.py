"""Select exploratory pre-test rolling windows using coverage alone."""

import argparse
import json
import platform
import shlex
from bisect import bisect_right
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from time import perf_counter

from content_data import sha256, write_csv, write_json
from rank_validation import evaluation_cases, read_ratings, training_history


START_PERCENTILES = range(50, 91, 5)
WINDOW_WIDTH = 10
MAX_WINDOWS = 3
FLOORS = {"primary_users": 20, "primary_pairs": 150, "sparse_users": 10, "sparse_pairs": 25}


def cutoff_at(timestamps, percentile):
    rank = (percentile * len(timestamps) + 99) // 100
    return timestamps[rank - 1]


def utc(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat()


def coverage(train, window):
    history, popularity = training_history(train)
    cases, totals = evaluation_cases(window, history, popularity)
    users = {u for u, _, _, _ in window}
    movies = {m for _, m, _, _ in window}
    report = {
        "train_events": len(train), "train_users": len(history), "train_movies": len(popularity),
        "window_events": len(window), "window_users": len(users), "window_movies": len(movies),
        "overlap_users": len(users & history.keys()), "overlap_movies": len(movies & popularity.keys()),
        "eligible_users": totals["eligible_users"], "eligible_events": totals["eligible_events"],
        "eligible_fraction": totals["eligible_events"] / len(window) if window else None,
        **{f"excluded_{reason}": block["events"] for reason, block in totals["excluded_events_by_reason"].items()},
    }
    for label in ("primary", "sparse"):
        groups = [case["relevance"][label] for case in cases.values() if case["relevance"][label]]
        report.update({f"{label}_users": len(groups), f"{label}_pairs": sum(map(len, groups)),
                       f"{label}_movies": len(set().union(*groups))})
    return report


def scan_windows(events):
    times = [row[3] for row in events]
    if not times or times != sorted(times):
        raise ValueError("The pre-test pool must be nonempty and sorted by timestamp")
    rows = []
    for lower in START_PERCENTILES:
        upper = lower + WINDOW_WIDTH
        start, end = (cutoff_at(times, p) for p in (lower, upper))
        left, right = (bisect_right(times, t) for t in (start, end))
        stats = coverage(events[:left], events[left:right])
        rows.append({"window": f"p{lower}-p{upper}", "cutoff": start, "end": end, "cutoff_utc": utc(start),
                     "end_utc": utc(end), "duration_days": round((end - start) / 86400, 3), **stats,
                     "qualifies": all(stats[key] >= minimum for key, minimum in FLOORS.items())})
    return rows


def select_windows(rows):
    qualified = sorted((row for row in rows if row["qualifies"]), key=lambda row: row["cutoff"])
    options = (group for size in range(1, MAX_WINDOWS + 1) for group in combinations(qualified, size)
               if all(a["end"] <= b["cutoff"] for a, b in zip(group, group[1:])))
    best = max(options, default=(), key=lambda group: (len(group), sum(row["primary_users"] for row in group),
                                                        sum(row["sparse_users"] for row in group),
                                                        tuple(-row["cutoff"] for row in group)))
    return [row["window"] for row in best]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/extensions/e1"))
    args = parser.parse_args()
    started = perf_counter()
    split = Path("outputs/latest-small")
    paths = [split / name for name in ("train.csv", "validation.csv", "summary.json")]
    original = json.loads(paths[-1].read_text(encoding="utf-8"))["splits"]
    train, validation = map(read_ratings, paths[:2])
    if (len(train) != original["partitions"]["train"]["events"]
            or len(validation) != original["partitions"]["validation"]["events"]
            or any(t > original["train_cutoff"] for _, _, _, t in train)
            or any(not original["train_cutoff"] < t <= original["validation_cutoff"] for _, _, _, t in validation)):
        raise ValueError("Pre-test ratings disagree with the original split summary")
    rows = scan_windows(train + validation)
    selected = select_windows(rows)
    for row in rows:
        row["selected"] = row["window"] in selected

    audit_path = Path("docs/results.json")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    split_hashes = {name: sha256(path) for name, path in zip(("train", "validation", "split_summary"), paths)}
    if any(digest != audit["provenance"]["frozen_input_sha256"][name] for name, digest in split_hashes.items()):
        raise ValueError("Pre-test split hashes differ from the frozen audit record")
    heldout = audit["coverage"]["heldout"]["test"]
    test_metrics = audit["recorded_ranking"]["test"]["popularity"]
    reference = {**audit["coverage"]["partitions"]["test"],
                 "overlap_users": audit["coverage"]["overlap"]["train_test"]["users"],
                 "overlap_movies": audit["coverage"]["overlap"]["train_test"]["movies"],
                 "eligible_users": heldout["eligible_users"], "eligible_events": heldout["eligible_pairs"],
                 **{f"{key}_{count}": test_metrics[key][source] for key in ("primary", "sparse")
                    for count, source in (("users", "users"), ("pairs", "relevant_pairs"), ("movies", "distinct_relevant_movies"))}}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    config = {"group": "E1", "pretest_events": len(train) + len(validation),
              "start_percentiles": list(START_PERCENTILES), "window_width_percentiles": WINDOW_WIDTH,
              "coverage_floors": FLOORS, "max_selected_windows": MAX_WINDOWS,
              "command": shlex.join([".venv/bin/python", "-B", "scripts/temporal_coverage.py",
                                     "--output-dir", str(args.output_dir)]),
              "input_sha256": {str(path): sha256(path) for path in
                               (*paths, audit_path, Path("EXTENSION_PROTOCOL.md"), Path("scripts/temporal_coverage.py"),
                                Path("scripts/rank_validation.py"))},
              "python": platform.python_version(), "platform": f"{platform.system()} {platform.machine()}",
              "wall_seconds": round(perf_counter() - started, 3)}
    write_json(args.output_dir / "config.json", config)
    write_csv(args.output_dir / "windows.csv", tuple(rows[0]), rows)
    write_json(args.output_dir / "coverage.json", {
        "windows": rows, "selected_windows": selected, "original_validation": coverage(train, validation),
        "historical_heldout_aggregate_only": reference, "limited_global_coverage": len(selected) < MAX_WINDOWS,
    })
    print(f"Audited {len(rows)} windows. Proposed windows: {', '.join(selected) or 'none'}")


if __name__ == "__main__":
    main()
