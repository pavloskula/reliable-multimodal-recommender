"""Compare a zero block with content appended to fixed random features."""

import argparse
import hashlib
import json
import math
import shlex
from pathlib import Path

import numpy as np
import torch

from content_data import sha256, write_csv, write_json
from graphsage_validation import (
    EPOCHS, HIDDEN, LEARNING_RATE, SEED, SMOKE_EPOCHS, WEIGHT_DECAY, GraphSAGE,
    check_graph, mean_graph, modality_features, normalized_feature_arrays, run_inputs, train_variant,
)

VARIANTS = ("random_plus_zeros", "random_plus_content")
LABEL = "exploratory validation comparison after held-out evaluation"
VALIDATION = Path("outputs/graphsage/validation")


def initial_state_hash(user_count, width, seed=SEED):
    torch.manual_seed(seed)
    digest = hashlib.sha256()
    for name, value in GraphSAGE(user_count, width).state_dict().items():
        digest.update(name.encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def compare(control, content):
    rows = []
    support_fields = ("users", "relevant_pairs", "distinct_relevant_movies")
    for cohort, results in control.items():
        support = {key: results[key] for key in support_fields}
        if any(support[key] != content[cohort][key] for key in support):
            raise ValueError(f"Validation metric support differs for {cohort}")
        for metric, left in results.items():
            if metric not in support_fields:
                right = content[cohort][metric]
                delta = right - left if left is not None and right is not None else None
                rows.append(dict(cohort=cohort, metric=metric, **support, control=left, content=right,
                                 content_minus_control=delta, absolute_difference=abs(delta) if delta is not None else None))
    return rows


def run(args, seed=SEED):
    torch.set_num_threads(2)
    args.device = "cpu"
    args.variants = ["multimodal"]
    users, movies, history, validation, cases, coverage, _, exports, inputs = run_inputs(args)
    original_config = VALIDATION / "config.json"
    original = json.loads(original_config.read_text(encoding="utf-8"))
    settings = {"seed": SEED, "hidden": HIDDEN, "layers": 2, "learning_rate": LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY, "epochs": EPOCHS, "device": args.device}
    if original["inputs"] != inputs or any(original[key] != value for key, value in settings.items()):
        raise ValueError("Ablation inputs or training settings differ from the saved validation run")

    edge_path = VALIDATION / "edges.npz"
    with np.load(edge_path, allow_pickle=False) as archive:
        saved = {name: archive[name] for name in archive.files}
    hashes = {name: hashlib.sha256(pairs.tobytes()).hexdigest() for name, pairs in saved.items()}
    if hashes != original["edge_hashes"]:
        raise ValueError("Saved edges differ from the original validation configuration")
    edges = {name: [tuple(pair) for pair in values.tolist()] for name, values in saved.items()}
    message, positives, negatives, snapshot = (edges[name] for name in
                                               ("message_passing", "supervised_positive", "supervised_negative", "validation_graph"))
    heldout = {(u, m) for u, m, _, _ in validation}
    observed = {(u, m) for u, seen in history.items() for m in seen}
    if (set(message) | set(positives) != observed or observed & set(negatives)
            or [u for u, _ in positives] != [u for u, _ in negatives]):
        raise ValueError("Ablation supervision differs from the training snapshot")
    upos = {user: i for i, user in enumerate(users)}
    mpos = {movie: i for i, movie in enumerate(movies)}
    train_graph = mean_graph(message, upos, mpos, args.device)
    validation_graph = mean_graph(snapshot, upos, mpos, args.device)
    check_graph(train_graph, set(message), users, movies, heldout | set(positives) | set(negatives))
    check_graph(validation_graph, observed, users, movies, heldout)
    positive = torch.tensor([(upos[u], mpos[m]) for u, m in positives])
    negative = torch.tensor([(upos[u], mpos[m]) for u, m in negatives])

    random_block = modality_features("random", {}, len(movies), args.device, seed=seed)
    arrays = normalized_feature_arrays(exports, movies, args.device)
    content_block = modality_features("multimodal", arrays, len(movies), args.device)
    features = {VARIANTS[0]: torch.cat((random_block, torch.zeros_like(content_block)), dim=1),
                VARIANTS[1]: torch.cat((random_block, content_block), dim=1)}
    random_width = random_block.shape[1]
    control, content = (features[name] for name in VARIANTS)
    if (control.shape != content.shape or not torch.equal(control[:, :random_width], content[:, :random_width])
            or torch.count_nonzero(control[:, random_width:]) or not torch.isfinite(content).all()):
        raise ValueError("Ablation inputs do not share the same random block and width")
    initial_states = {name: initial_state_hash(len(users), matrix.shape[1], seed) for name, matrix in features.items()}
    if len(set(initial_states.values())) != 1:
        raise ValueError("Ablation models could not share the same initial weights")

    epochs = SMOKE_EPOCHS if args.smoke else EPOCHS
    command = [".venv/bin/python", "scripts/graphsage_ablation.py", "--output-dir", str(args.output_dir)]
    if args.smoke:
        command.append("--smoke")
    if seed != SEED:
        command.extend(("--seed", str(seed)))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_json(args.output_dir / "config.json", {
        "label": LABEL, "partition": "validation", "smoke": args.smoke, "command": shlex.join(command),
        **settings, "seed": seed, "edge_seed": SEED, "epochs": epochs, "torch_version": torch.__version__, "variants": list(VARIANTS),
        "inputs": inputs, "validation_config": {"path": str(original_config), "sha256": sha256(original_config)},
        "edge_source": {"path": str(edge_path), "sha256": sha256(edge_path)}, "edge_hashes": hashes,
        "edge_counts": {name: len(pairs) for name, pairs in edges.items()}, "coverage": coverage,
        "random_width": random_width, "appended_width": content_block.shape[1], "input_width": control.shape[1],
        "shared_random_sha256": hashlib.sha256(random_block.numpy().tobytes()).hexdigest(),
        "initial_state_sha256_by_variant": initial_states, "checkpoint_rule": original["checkpoint_rule"],
    })

    results = {}
    for name, matrix in features.items():
        _, results[name], _ = train_variant(name, matrix, train_graph, validation_graph, positive, negative,
                                            cases, upos, movies, epochs, args.output_dir, seed=seed)
        if not all(math.isfinite(row["loss"]) for row in results[name]["epoch_history"]):
            raise ValueError(f"{name} had a non-finite loss")
    if len({model["trainable_parameters"] for model in results.values()}) != 1:
        raise ValueError("Ablation models have different parameter counts")
    rows = compare(*(results[name]["metrics"] for name in VARIANTS))
    write_csv(args.output_dir / "paired_table.csv", tuple(rows[0]), rows)
    report = {"label": LABEL, "partition": "validation", "smoke": args.smoke, "models": results, "paired": rows}
    write_json(args.output_dir / "paired_metrics.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    args.split_dir = Path("outputs/latest-small")
    args.baselines = Path("outputs/ranking/validation_metrics.json")
    args.text = Path("outputs/content/text/features.npz")
    args.poster = Path("outputs/content/poster/features.npz")
    run(args, seed=args.seed)


if __name__ == "__main__":
    main()
