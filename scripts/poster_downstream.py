"""Compare matched E7 poster exports on the original E2 rolling windows."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import torch

from content_data import sha256, write_csv, write_json
from extension_artifacts import record_run
from graphsage_ablation import compare
from graphsage_validation import EPOCHS, candidate_rankings, load_catalog, modality_features, normalized_feature_arrays, open_features
from multiseed_ablation import summarize_rows
from preference_evaluation import E2, SEEDS, setting_for_window
from rank_validation import evaluate
from rolling_evaluation import DEVELOPMENT, load_development, fit_final, read_json, support


ARMS = ("frozen", "layer4")


def paired_exports(directory, catalog, manifest_hash):
    status_path = directory / "poster_status.csv"
    with status_path.open(newline="", encoding="utf-8") as source:
        rows = [row for row in csv.DictReader(source) if row["partition"] == "catalog"]
    ids = {int(row["movieId"]) for row in rows}
    available = {int(row["movieId"]) for row in rows if row["status"] == "decoded"}
    if len(rows) != len(ids) or ids != catalog.keys() or any(catalog[m]["has_poster"] != "1" for m in available):
        raise ValueError("E7 decode log differs from the original catalog or resolves unverified posters")
    expected = {movie: {"has_poster": str(int(movie in available))} for movie in catalog}
    inputs = [status_path]
    reports = {}
    versions = {}
    exports = {}
    for arm in ARMS:
        folder = directory / arm
        config, result, vectors = (folder / name for name in ("config.json", "validation_metrics.json", "features.npz"))
        settings, metrics = read_json(config), read_json(result)
        if (settings["smoke"] or settings["arm"] != arm or settings["epochs"] != 5
                or settings["inputs"]["manifest"] != manifest_hash or settings["poster_status_sha256"] != sha256(status_path)
                or not metrics["export_verified"] or metrics["feature_sha256"] != sha256(vectors)
                or metrics["config_sha256"] != sha256(config)):
            raise ValueError(f"Expected a verified full catalog E7 export for {arm}")
        exports[arm] = open_features(vectors, expected, 512, "has_poster")[0]
        reports[arm] = metrics
        versions[arm] = {k: v for k, v in settings.items() if k not in {"arm", "layer4_lr", "trainable_parameters"}}
        inputs.extend((config, result, vectors))
    if versions["frozen"] != versions["layer4"]:
        raise ValueError("E7 runs differ in shared encoder configuration or initial weights")
    return exports, inputs, reports


def paired_row(row):
    return {key.replace("content", "layer4").replace("control", "frozen"): value for key, value in row.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exports", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--multimodal", action="store_true", help="Run the separate optional multimodal comparison")
    args = parser.parse_args()
    started = perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    development, windows = load_development()
    previous = read_json(E2 / "summary.json")["windows"]
    e2_config = read_json(E2 / "config.json")
    if any(sha256(Path(path)) != digest for path, digest in e2_config["input_sha256"].items()):
        raise ValueError("E2 inputs have changed")
    manifest = DEVELOPMENT / "movie_manifest.csv"
    catalog = load_catalog(manifest)
    exports, inputs, genre = paired_exports(args.exports, catalog, sha256(manifest))
    feature_variant = "multimodal" if args.multimodal else "poster"
    arms = {name: {"poster": export} for name, export in exports.items()}
    if args.multimodal:
        text_path = Path("outputs/content/text/features.npz")
        text_vectors = open_features(text_path, catalog, 128, "has_plot")[0]
        for arrays in arms.values():
            arrays["text"] = text_vectors
        inputs.append(text_path)
    output = args.output_dir
    record_run(output, [*inputs, *e2_config["input_sha256"], "docs/e6_e7_execution.md", E2 / "config.json",
                       E2 / "summary.json", *(E2 / w["window"] / f for w in windows for f in ("edges.npz", "cases.json"))],
               [f"scripts/{name}.py" for name in ("poster_downstream", "preference_evaluation", "rolling_evaluation",
                 "temporal_coverage", "graphsage_validation", "rank_validation", "graphsage_ablation", "multiseed_ablation",
                 "content_data", "extension_artifacts")], {"stage": "E7 downstream", "feature_variant": feature_variant,
                "seeds": SEEDS, "epochs": EPOCHS, "deterministic_algorithms": True, "checkpoint_rule": "final epoch only"})
    table, aggregate, timings = [], [], []
    for window in windows:
        name = window["window"]
        folder = output / name
        folder.mkdir()
        frozen, train_graph, eval_graph, users, upos, movies, cases, _, pairs, _ = setting_for_window(
            window, development, previous[name], arms["frozen"], feature_variant=feature_variant)
        tuned = modality_features(feature_variant, normalized_feature_arrays(arms["layer4"], movies, "cpu"), len(movies), "cpu")
        rows = []
        for seed in SEEDS:
            models = {}
            for arm, features in zip(ARMS, (frozen, tuned)):
                model, losses, seconds, init = fit_final(features, train_graph, *pairs, len(users), EPOCHS, seed=seed)
                rankings = candidate_rankings(model, features, eval_graph, cases, upos, movies)
                metrics = evaluate(cases, rankings)
                if support(metrics) != previous[name]["support"]:
                    raise ValueError("Downstream support differs from E2")
                checkpoint = folder / f"{seed}_{arm}.pt"
                torch.save({"state_dict": model.state_dict(), "movie_ids": movies, "user_ids": users,
                            "input_width": features.shape[1], "seed": seed, "arm": arm, "epoch": EPOCHS}, checkpoint)
                provenance = {"seed": seed, "arm": arm, "parameters": sum(p.numel() for p in model.parameters()),
                              "training_seconds": seconds, "initial_sha256": init, "checkpoint_sha256": sha256(checkpoint)}
                models[arm] = {**provenance, "loss_history": losses, "rankings": rankings, "metrics": metrics}
                write_json(checkpoint.with_suffix(".json"), models[arm])
                timings.append({"window": name, **provenance})
            if models["frozen"]["initial_sha256"] != models["layer4"]["initial_sha256"]:
                raise ValueError("Downstream initial weights were not matched")
            rows.extend({"window": name, "seed": seed, **row} for row in compare(models["frozen"]["metrics"], models["layer4"]["metrics"]))
        table.extend(paired_row(row) for row in rows)
        aggregate.extend({"window": name, **paired_row(row)} for row in summarize_rows(rows))
    lines = [{"window": name, **previous[name]["models"]["popularity"]["metrics"]["primary"]} for name in previous]
    for name, rows in (("paired_runs", table), ("paired_summary", aggregate), ("runtime", timings), ("e2_popularity", lines)):
        write_csv(output / f"{name}.csv", tuple(rows[0]), rows)
    write_json(output / "summary.json", {"label": "exploratory downstream rankings", "feature_variant": feature_variant,
               "wall_seconds": perf_counter() - started, "aggregate": aggregate,
               "separate_genre_results": {name: {k: row[k] for k in ("macro_f1", "micro_f1")}
                                          for name, row in genre.items()}})


if __name__ == "__main__":
    main()
