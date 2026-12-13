"""Train the exploratory E7 poster encoders and export catalog features."""

import hashlib
import json
import math
import os
import shutil
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import PIL
import sklearn
import torch
import torchvision
from sklearn.metrics import precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18

from content_data import (branch_arguments, export_features, label_matrix, load_partitions,
                          sha256, validation_metrics, write_csv, write_json)
from poster_features import STATUS_FIELDS, open_poster


ARMS = ("frozen", "layer4")
SEED = 42
BATCH_SIZE = 64
EPOCHS = 5
WEIGHTS = ResNet18_Weights.IMAGENET1K_V1


def build_model(genres, variant, weights=WEIGHTS):
    torch.manual_seed(SEED)
    model = resnet18(weights=weights)
    model.requires_grad_(False)
    model.fc = nn.Linear(model.fc.in_features, genres)
    if variant == "layer4":
        model.layer4.requires_grad_(True)
    return model


def training_mode(model):
    model.train()
    # Keep BatchNorm running statistics fixed in both arms.
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()


def tensor_hash(items):
    digest = hashlib.sha256()
    for name, value in items:
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def batchnorm_hash(model):
    return tensor_hash((name, value) for name, value in model.named_buffers()
                       if name.endswith(("running_mean", "running_var", "num_batches_tracked")))


class Posters(Dataset):
    def __init__(self, rows, data_dir, genres=None):
        self.rows = rows
        self.data_dir = data_dir
        self.transform = WEIGHTS.transforms()
        self.labels = torch.from_numpy(label_matrix(rows, genres)).float() if genres is not None else None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        image, path, _, error = open_poster(self.rows[index], self.data_dir)
        if image is None:
            raise RuntimeError(f"Audited poster became unavailable: {path} {error}")
        image = self.transform(image)
        return (image, self.labels[index]) if self.labels is not None else image


def scan_images(partitions, data_dir):
    decoded, statuses = {}, []
    hashes = {}
    for name, movies in partitions.items():
        decoded[name] = []
        for movie in movies:
            image, path, status, error = open_poster(movie, data_dir)
            statuses.append(dict(partition=name, movieId=movie["movieId"], poster_path=path, status=status, error=error))
            if image is not None:
                decoded[name].append(movie)
                if path not in hashes:
                    hashes[path] = sha256(data_dir / path)
    return decoded, statuses, hashes


def save_checkpoint(path, payload):
    temporary = path.with_suffix(".pending")
    torch.save(payload, temporary)
    temporary.replace(path)


def restore_checkpoint(path, signature, model, optimizer):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    if saved["signature"] != signature:
        raise ValueError(f"Cannot resume with different inputs, source or runtime: {path}")
    model.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    return saved["loss_history"]


def train_epoch(model, optimizer, dataset, workers, epoch):
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=workers, pin_memory=True,
                        generator=torch.Generator().manual_seed(SEED + epoch))
    training_mode(model)
    total = 0.0
    criterion = nn.BCEWithLogitsLoss()
    started = perf_counter()
    for images, labels in loader:
        optimizer.zero_grad()
        loss = criterion(model(images.cuda(non_blocking=True)), labels.cuda(non_blocking=True))
        loss.backward()
        optimizer.step()
        total += loss.item() * len(images)
    return {"epoch": epoch, "loss": total / len(dataset), "seconds": perf_counter() - started}


def encode(model, rows, args, *, probabilities):
    dataset = Posters(rows, args.data_dir)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, num_workers=args.workers, pin_memory=True)
    model.eval()
    chunks = []
    with torch.inference_mode():
        for images in loader:
            chunks.append(model(images.cuda(non_blocking=True)).cpu())
    tensor = torch.cat(chunks)
    return (tensor.sigmoid() if probabilities else tensor).numpy()


def genre_report(train, validation, genres, probabilities):
    report = validation_metrics(train, validation, genres, probabilities)
    truth = label_matrix(validation, genres)
    predicted = probabilities >= report["threshold"]
    precision, recall, f1, _ = precision_recall_fscore_support(truth, predicted, average=None, zero_division=0)
    report["per_genre"] = {genre: {**report["genre_support"][genre], "precision": float(precision[i]),
                                   "recall": float(recall[i]), "f1": float(f1[i])} for i, genre in enumerate(genres)}
    misses = truth & ~predicted
    extra = predicted & ~truth
    cases = {}
    for kind, errors in (("missed_genres", misses), ("extra_genres", extra)):
        examples = sorted(range(len(validation)), key=lambda i: (-errors[i].sum(), validation[i]["movieId"]))[:3]
        cases[kind] = [{"movieId": validation[i]["movieId"], "title": validation[i]["title"],
                        "expected": [g for g, flag in zip(genres, truth[i]) if flag],
                        "predicted": [g for g, flag in zip(genres, predicted[i]) if flag]} for i in examples if errors[i].any()]
    report["failure_cases"] = cases
    return report


def verify_export(path, catalog, decoded):
    ids = np.asarray([row["movieId"] for row in catalog], dtype=np.int64)
    present = {row["movieId"] for row in decoded}
    expected = np.asarray([movie in present for movie in ids], dtype=bool)
    with np.load(path, allow_pickle=False) as archive:
        if (len(set(ids)) != len(ids) or not np.array_equal(archive["movie_ids"], ids) or archive["movie_ids"].dtype != np.int64
                or not np.array_equal(archive["available"], expected) or archive["available"].dtype != np.bool_
                or archive["features"].shape != (len(ids), 512) or archive["features"].dtype != np.float32
                or not np.isfinite(archive["features"]).all() or np.any(archive["features"][~expected])):
            raise ValueError("Export failed movie ID, availability or feature shape checks")


def preserve_record(path, write):
    temporary = path.with_suffix(".pending")
    write(temporary)
    if path.exists() and sha256(path) != sha256(temporary):
        temporary.unlink()
        raise ValueError(f"E7 inputs differ from the existing record: {path}")
    temporary.replace(path)


def run_arm(variant, args, base, audit, partitions, decoded):
    output = args.output_dir / variant
    output.mkdir(exist_ok=True)
    epochs = 1 if args.smoke else EPOCHS
    model = build_model(len(audit["genres"]), variant).cuda()
    batchnorm = batchnorm_hash(model)
    head = tensor_hash(model.fc.named_parameters())
    groups = [{"params": model.fc.parameters(), "lr": 0.001}]
    if variant == "layer4":
        groups.append({"params": model.layer4.parameters(), "lr": 0.00001})
    optimizer = torch.optim.Adam(groups)
    config = {**base, "arm": variant, "epochs": epochs, "seed": SEED, "batch_size": BATCH_SIZE,
              "head_lr": 0.001, "layer4_lr": 0.00001 if variant == "layer4" else None,
              "initial_head_sha256": head, "initial_bn_sha256": batchnorm,
              "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)}
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    checkpoint = output / "checkpoint.pt"
    history = restore_checkpoint(checkpoint, signature, model, optimizer) if checkpoint.is_file() else []
    if len(history) > epochs or (args.stage == "export" and len(history) != epochs):
        raise ValueError(f"Export requires a completed {epochs}-epoch checkpoint for {variant}")
    write_json(output / "config.json", config)
    if args.stage != "export" and len(history) < epochs:
        data = Posters(decoded["train"], args.data_dir, audit["genres"])
        for epoch in range(len(history) + 1, epochs + 1):
            history.append(train_epoch(model, optimizer, data, args.workers, epoch))
            if not math.isfinite(history[-1]["loss"]):
                raise ValueError(f"Non-finite training loss in {variant} epoch {epoch}")
            if batchnorm_hash(model) != batchnorm:
                raise ValueError("BatchNorm state changed in E7")
            save_checkpoint(checkpoint, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                         "loss_history": history, "signature": signature})
            print(f"{variant} epoch {epoch}/{epochs}: {history[-1]['loss']:.5f}", flush=True)
    if batchnorm_hash(model) != batchnorm:
        raise ValueError("Checkpoint BatchNorm state differs from the frozen buffers")
    write_csv(output / "training_history.csv", ("epoch", "loss", "seconds"), history)
    if args.stage == "train":
        return

    started = perf_counter()
    probabilities = encode(model, decoded["validation"], args, probabilities=True)
    metrics = genre_report(decoded["train"], decoded["validation"], audit["genres"], probabilities)
    model.fc = nn.Identity()
    features = encode(model, decoded["catalog"], args, probabilities=False)
    temporary = output / "features.pending.npz"
    info = export_features(temporary, partitions["catalog"], decoded["catalog"], features, 512)
    verify_export(temporary, partitions["catalog"], decoded["catalog"])
    feature_path = output / "features.npz"
    temporary.replace(feature_path)
    write_json(output / "validation_metrics.json", {**metrics, "features": info, "export_verified": True,
               "feature_sha256": sha256(feature_path), "checkpoint_sha256": sha256(checkpoint),
               "config_sha256": sha256(output / "config.json"), "training_seconds": sum(row["seconds"] for row in history),
               "validation_and_export_seconds": perf_counter() - started})
    print(f"{variant} macro F1 {metrics['macro_f1']:.5f}, micro F1 {metrics['micro_f1']:.5f}", flush=True)


def main():
    parser = branch_arguments(__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--arm", choices=(*ARMS, "both"), default="both")
    parser.add_argument("--stage", choices=("train", "export", "both"), default="both")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("E7 training and export require the Colab GPU runtime")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before launching E7")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    partitions, audit = load_partitions(args)
    decoded, statuses, hashes = scan_images(partitions, args.data_dir)
    if any(not rows for rows in decoded.values()):
        raise ValueError("E7 needs decoded movies in every partition")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source_dir = args.output_dir / "source"
    source_dir.mkdir(exist_ok=True)
    all_sources = [Path(__file__), Path(__file__).with_name("content_data.py"), Path(__file__).with_name("poster_features.py")]
    for source in all_sources:
        target = source_dir / source.name
        if target.exists() and sha256(target) != sha256(source):
            raise ValueError(f"E7 source differs from the existing run: {source.name}")
        if not target.exists():
            shutil.copyfile(source, target)
    preserve_record(args.output_dir / "poster_status.csv", lambda path: write_csv(path, STATUS_FIELDS, statuses))
    preserve_record(args.output_dir / "poster_sha256.json", lambda path: write_json(path, hashes))
    base = {"label": "exploratory E7", "smoke": args.smoke, "inputs": audit["sha256"],
            "source_sha256": {path.name: sha256(path) for path in all_sources},
            "poster_status_sha256": sha256(args.output_dir / "poster_status.csv"),
            "poster_bytes_sha256": sha256(args.output_dir / "poster_sha256.json"), "weights": WEIGHTS.url,
            "workers": args.workers, "genres": audit["genres"], "decoded": {k: len(v) for k, v in decoded.items()},
            "statuses": {name: dict(Counter(row["status"] for row in statuses if row["partition"] == name))
                         for name in partitions},
            "runtime": {"python": sys.version.split()[0], "torch": str(torch.__version__), "cuda": torch.version.cuda,
                        "torchvision": torchvision.__version__, "pillow": PIL.__version__, "numpy": np.__version__,
                        "sklearn": sklearn.__version__, "gpu": torch.cuda.get_device_name(),
                        "deterministic_algorithms": True, "tf32": False}}
    for variant in ARMS if args.arm == "both" else (args.arm,):
        run_arm(variant, args, base, audit, partitions, decoded)


if __name__ == "__main__":
    main()
