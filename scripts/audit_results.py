"""Summarize saved experiment artifacts without training or scoring a model."""

import argparse
import json
import statistics
from collections import Counter, defaultdict
from importlib.metadata import version
from itertools import combinations
from pathlib import Path
from platform import machine, python_version, system

from content_data import sha256, write_json
from rank_validation import evaluation_cases, read_ratings, training_history
from verify_frozen import HISTORICAL_REF, verify_frozen


OUTPUTS = Path("outputs")
MODELS = ("popularity", "item_item_knn", "random", "poster", "plot", "multimodal")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def distribution(values):
    values = sorted(values)
    if not values:
        return None
    quartiles = statistics.quantiles(values, n=4, method="inclusive") if len(values) > 1 else values * 3
    return dict(zip(("min", "p25", "median", "p75", "max"), (values[0], *quartiles, values[-1])))


def coverage_audit(splits, history, popularity, cases):
    users = {name: {u for u, _, _, _ in rows} for name, rows in splits.items()}
    movies = {name: {m for _, m, _, _ in rows} for name, rows in splits.items()}
    report = {
        "partitions": {name: {"users": len(users[name]), "movies": len(movies[name]), "events": len(rows)}
                       for name, rows in splits.items()},
        "overlap": {f"{a}_{b}": {"users": len(users[a] & users[b]), "movies": len(movies[a] & movies[b])}
                    for a, b in combinations(splits, 2)},
        "test_users_first_seen_in_validation": len((users["test"] & users["validation"]) - users["train"]),
        "all_training_users_history": distribution(map(len, history.values())),
        "heldout": {},
    }
    for name in ("validation", "test"):
        seen_users = users[name] & users["train"]
        eligible = cases[name]
        events = Counter()
        timestamps = defaultdict(list)
        for user, movie, _, timestamp in splits[name]:
            events[user in history, movie in popularity] += 1
            timestamps[user].append(timestamp)
        new_users = users[name] - seen_users
        report["heldout"][name] = {
            "events_by_train_overlap": {
                "known_user_known_movie": events[True, True], "known_user_new_movie": events[True, False],
                "new_user_known_movie": events[False, True], "new_user_new_movie": events[False, False],
            },
            "eligible_users": len(eligible),
            "eligible_pairs": sum(len(case["relevance"]["secondary"]) for case in eligible.values()),
            "distinct_eligible_movies": len(set().union(*(case["relevance"]["secondary"] for case in eligible.values()))),
            "known_user_training_history": distribution(len(history[user]) for user in seen_users),
            "eligible_user_training_history": distribution(len(history[user]) for user in eligible),
            "events_per_known_user_in_window": distribution(len(timestamps[user]) for user in seen_users),
            "events_per_new_user_in_window": distribution(len(timestamps[user]) for user in new_users),
            "new_users_within_24h_in_window": sum(max(timestamps[u]) - min(timestamps[u]) <= 86400 for u in new_users),
            "new_users": len(new_users),
        }
    return report


def retrospective(cases, popularity, rankings, reference):
    primary = {u: case["relevance"]["primary"] for u, case in cases.items() if case["relevance"]["primary"]}
    sparse = {u: case["relevance"]["sparse"] for u, case in cases.items() if case["relevance"]["sparse"]}
    results = {}
    for name, ranked in rankings.items():
        if ranked.keys() != cases.keys():
            raise ValueError(f"Saved rankings for {name} have unexpected users")
        if any(len(set(items)) != min(10, len(cases[u]["candidates"])) or len(items) != len(set(items))
               or not set(items) <= cases[u]["candidates"] for u, items in ranked.items()):
            raise ValueError(f"Saved rankings for {name} have invalid candidates")
        hits = {u: len(set(ranked[u]) & relevant) for u, relevant in primary.items()}
        recalls = [count / len(primary[u]) for u, count in hits.items()]
        earlier = {u: len(set(rankings[reference][u]) & relevant) for u, relevant in primary.items()}
        sparse_slots = [m for items in ranked.values() for m in items if 1 <= popularity[m] <= 5]
        results[name] = {
            "primary_users_with_hit": sum(count > 0 for count in hits.values()),
            "primary_hits": sum(hits.values()), "max_primary_hits_for_one_user": max(hits.values(), default=0),
            "per_user_primary_recall": distribution(recalls),
            "more_same_fewer_primary_hits_vs_reference": [sum(hits[u] > earlier[u] for u in hits),
                                                           sum(hits[u] == earlier[u] for u in hits),
                                                           sum(hits[u] < earlier[u] for u in hits)],
            "sparse_top10_slots_all_users": len(sparse_slots), "distinct_sparse_movies_recommended": len(set(sparse_slots)),
            "sparse_hits": sum(len(set(ranked[u]) & relevant) for u, relevant in sparse.items()),
        }
    return {
        "reference_model": reference, "eligible_users": len(cases), "primary_users": len(primary),
        "primary_pairs": sum(map(len, primary.values())), "sparse_users": len(sparse),
        "sparse_relevant_pairs_by_train_events_1_to_5": [sum(popularity[m] == n for items in sparse.values() for m in items)
                                                         for n in range(1, 6)],
        "models": results,
    }


def verify_walkthrough(data, audit, genre, validation, test, stresses, ablation):
    path = Path("notebooks/project_walkthrough.ipynb")
    cells = {cell["id"]: "".join(cell["source"]) for cell in read(path)["cells"]}
    counts = [data["manifest"][key] for key in ("catalog_movies", "with_plot")]
    counts += [data["splits"]["input_events"], *(part["events"] for part in data["splits"]["partitions"].values())]
    counts += [audit["encoder_source_movies"], *audit["split_counts"].values(), *audit["exclusion_reasons"].values()]
    for count in counts:
        if f"{count:,}" not in cells["features"]:
            raise ValueError(f"Walkthrough missing count {count}")
    for row in genre.values():
        expected = f"| {row['validation_movies']:,} | {row['macro_f1']:.5f} | {row['micro_f1']:.5f} |"
        if expected not in cells["features"]:
            raise ValueError(f"Walkthrough genre row mismatch: {expected}")

    def check_rows(section, expected):
        lines = [line for line in section.splitlines() if line.startswith("| ")][1:]
        actual = [tuple(part.strip() for part in line.split("|")[2:-1]) for line in lines]
        if actual != expected:
            raise ValueError(f"Walkthrough table mismatch: {actual} != {expected}")

    val_section, test_section = cells["ranking"].split("### Frozen held-out comparison")
    for section, scores, groups in ((val_section, validation, ("primary",)), (test_section, test, ("primary", "secondary"))):
        check_rows(section, [tuple(f"{scores[model][group][metric]:.5f}" for group in groups
                                   for metric in ("recall_at_10", "ndcg_at_10")) for model in MODELS])
        for group in groups + ("sparse",):
            support = scores["popularity"][group]
            if f"{support['users']} users and {support['relevant_pairs']:,} relevant pairs" not in section:
                raise ValueError(f"Walkthrough missing support for {group}")
    labels = ("Observed", "Mask posters", "Mask plots", "Mask both")
    check_rows(cells["stress"], [(label, f"{row['delta_from_observed']['primary']['recall_at_10']:+.5f}",
                                  f"{row['delta_from_observed']['primary']['ndcg_at_10']:+.5f}",
                                  f"{row['mean_top_10_overlap']:.5f}")
                                 for stress in stresses.values() for label, row in zip(labels, stress["conditions"].values())])
    for stress in stresses.values():
        for phrase in (f"{stress['masked_movies']:,} of {stress['eligible_movies']:,}",
                       f"seed **{stress['seed']}**", f"**{stress['overlap_users']}** overlap users"):
            if phrase not in cells["stress"]:
                raise ValueError(f"Walkthrough missing mask detail: {phrase}")
    check_rows(cells["ablation"], [(f"{r['users']} / {r['relevant_pairs']}", f"{r['control']:.5f}", f"{r['content']:.5f}",
                                    f"{r['content_minus_control']:+.5f}") for r in ablation])


def provenance(config, frozen, poster, poster_metrics, historical_ref):
    started = read(OUTPUTS / "graphsage/test/score_started.json")
    _, frozen_hash = verify_frozen(OUTPUTS / "graphsage/test", historical_ref)
    poster_config = read(poster)
    text_config = read(OUTPUTS / "content/text/config.json")
    if (poster_config["smoke"] or poster_config["device"] != "cuda"
            or poster_config["input_sha256"] != text_config["input_sha256"]):
        raise ValueError("Colab provenance does not match the full encoder split")
    return {
        "local_audit_environment": {"python": python_version(), "platform": f"{system()} {machine()}",
                                    **{name: version(name) for name in
                                       ("numpy", "scipy", "scikit-learn", "joblib", "torch", "torchvision", "pillow", "threadpoolctl")}},
        "text_training_versions": text_config["versions"],
        "local_poster_smoke_versions": read(OUTPUTS / "content/poster-smoke/config.json")["versions"],
        "colab_full_poster": {"device": poster_config["device_name"], "versions": poster_config["versions"],
                              "weights": poster_config["backbone"]["weights"], "epochs": poster_config["head"]["epochs"],
                              "config_sha256": sha256(poster), "metrics_sha256": sha256(poster_metrics)},
        "graphsage": {key: config[key] for key in ("device", "torch_version", "seed", "epochs", "hidden", "layers", "edge_counts", "edge_hashes")},
        "negative_pairs_later_observed": {"validation": config["negative_pairs_later_observed_in_validation"],
                                         "test": frozen["negative_pairs_later_observed_in_test"]},
        "checkpoints": frozen["checkpoints"], "frozen_at_utc": frozen["frozen_at_utc"],
        "score_started_at_utc": started["started_at_utc"], "frozen_sha256": frozen_hash,
        "frozen_input_sha256": {name: entry["sha256"] for name, entry in frozen["files"].items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poster-config", type=Path, required=True)
    parser.add_argument("--poster-metrics", type=Path, required=True)
    parser.add_argument("--historical-ref", default=HISTORICAL_REF)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    gs = OUTPUTS / "graphsage"
    splits = {name: read_ratings(OUTPUTS / f"latest-small/{name}.csv") for name in ("train", "validation", "test")}
    history, popularity = training_history(splits["train"])
    cases = {name: evaluation_cases(splits[name], history, popularity)[0] for name in ("validation", "test")}
    data = read(OUTPUTS / "latest-small/summary.json")
    audit = read(OUTPUTS / "content/audit/audit.json")
    poster = read(args.poster_metrics)
    text = read(OUTPUTS / "content/text/validation_metrics.json")
    genre = {**poster["validation"], "text_tfidf": text["validation"]}
    genre_summary = {name: {key: row[key] for key in ("train_movies", "validation_movies", "validation_label_assignments", "threshold", "macro_f1", "micro_f1")}
                     for name, row in genre.items()}
    val_run = read(gs / "validation/validation_metrics.json")
    validation = val_run["baselines"] | {name: row["metrics"] for name, row in val_run["models"].items()}
    test_run = read(gs / "test/test_metrics.json")
    test = test_run["models"]
    stresses = {"validation": read(gs / "validation/stress_test.json"), "test": read(gs / "test/test_stress.json")}
    ablation = read(gs / "exploratory_ablation/validation/paired_metrics.json")["paired"]
    verify_walkthrough(data, audit, genre_summary, validation, test, stresses, ablation)
    stress_summary = {name: {**{k: row[k] for k in ("seed", "eligible_movies", "masked_movies", "overlap_users")},
                             "conditions": {c: {k: v[k] for k in ("delta_from_observed", "mean_top_10_overlap")}
                                            for c, v in row["conditions"].items()}} for name, row in stresses.items()}
    validation_ranks = {name: read(gs / f"validation/{name}_rankings.json") for name in val_run["models"]}
    test_ranks = read(gs / "test/test_rankings.json")
    analysis = {name: retrospective(cases[name], popularity,
                                    {m: {int(u): items for u, items in ranked.items()} for m, ranked in ranks.items()}, reference)
                for name, ranks, reference in (("validation", validation_ranks, "random"), ("test", test_ranks, "popularity"))}
    coverage = coverage_audit(splits, history, popularity, cases)
    for name, run in (("validation", val_run), ("test", test_run)):
        eligible = coverage["heldout"][name]
        saved = run["coverage"]
        if (eligible["eligible_users"], eligible["eligible_pairs"]) != (saved["eligible_users"], saved["eligible_events"]):
            raise ValueError(f"Audit eligibility differs from saved {name} coverage")
    frozen = read(gs / "test/frozen_run.json")
    report = {
        "description": "Retrospective aggregates from saved rankings and experiment artifacts",
        "coverage": coverage, "retrospective": analysis,
        "recorded_genre_validation": genre_summary, "recorded_ranking": {"validation": validation, "test": test},
        "recorded_stress": stress_summary, "recorded_post_test_validation_ablation": ablation,
        "provenance": provenance(read(gs / "validation/config.json"), frozen, args.poster_config,
                                 args.poster_metrics, args.historical_ref),
    }
    write_json(args.output, report)
    print(f"Verified walkthrough tables and frozen input hashes. Wrote aggregate audit to {args.output}")


if __name__ == "__main__":
    main()
