"""Decode posters, fit a genre head, and export frozen ResNet18 features."""

import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, __version__ as pillow_version

from content_data import (
    THRESHOLDS, branch_arguments, export_features, label_matrix, load_partitions,
    validation_metrics, write_csv, write_json,
)

STATUS_FIELDS = ("partition", "movieId", "poster_path", "status", "error")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def open_poster(movie, data_dir):
    reference = movie["poster_file"].strip()
    if not reference:
        return None, "", "missing_reference", ""
    filename = Path(reference)
    if (movie["tmdbId"] is None or filename.name != reference
            or filename.stem != str(movie["tmdbId"]) or filename.suffix.lower() not in IMAGE_EXTENSIONS):
        return None, reference, "invalid_reference", "Poster filename does not match the known TMDB ID"
    relative = (Path("posters") / filename).as_posix()
    if "poster_path" in movie and not movie["poster_path"]:
        return None, relative, "unresolved_reference", "No resolved poster path in the manifest"
    if movie.get("poster_path", relative) != relative:
        return None, relative, "invalid_reference", "Manifest path differs from the verified filename"
    try:
        with Image.open(data_dir / relative) as source:
            image = source.convert("RGB")
            image.load()
    except FileNotFoundError as error:
        return None, relative, "missing_file", str(error)
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        return None, relative, "decode_failed", str(error)
    return image, relative, "decoded", ""


def collect_posters(partition, movies, data_dir, batch_size, encode):
    statuses, decoded, feature_batches = [], [], []
    for offset in range(0, len(movies), batch_size):
        images = []
        for movie in movies[offset:offset + batch_size]:
            image, path, status, error = open_poster(movie, data_dir)
            statuses.append(dict(partition=partition, movieId=movie["movieId"], poster_path=path,
                                 status=status, error=error))
            if image is not None:
                decoded.append(movie)
                images.append(image)
        if images and encode is not None:
            feature_batches.append(encode(images))
    counts = dict(sorted(Counter(row["status"] for row in statuses).items()))
    print(f"{partition}: decoded {len(decoded)} of {len(movies)} posters", flush=True)
    return decoded, statuses, feature_batches, {"movies": len(movies), "decoded": len(decoded), "status_counts": counts}


def frozen_backbone(device):
    import torch
    from torch import nn
    from torchvision.models import ResNet18_Weights, resnet18

    weights = ResNet18_Weights.IMAGENET1K_V1
    backbone = resnet18(weights=weights)
    dimensions = backbone.fc.in_features
    backbone.fc = nn.Identity()
    backbone.requires_grad_(False).eval().to(device)
    preprocess = weights.transforms()

    def encode(images):
        with torch.inference_mode():
            batch = torch.stack([preprocess(image) for image in images]).to(device)
            return backbone(batch).cpu().numpy()

    return encode, dimensions, weights.url


def train_genre_head(train_vectors, validation_vectors, labels, device, epochs, batch_size, seed):
    import torch
    from torch import nn

    head = nn.Linear(train_vectors.shape[1], labels.shape[1]).to(device)
    optimizer = torch.optim.Adam(head.parameters(), lr=0.001)
    loss_fn = nn.BCEWithLogitsLoss()
    vectors = torch.as_tensor(train_vectors, device=device)
    targets = torch.as_tensor(labels, device=device, dtype=torch.float32)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    head.train()
    for _ in range(epochs):
        for indices in torch.randperm(len(vectors), generator=rng).split(batch_size):
            indices = indices.to(device)
            optimizer.zero_grad()
            loss_fn(head(vectors[indices]), targets[indices]).backward()
            optimizer.step()
    head.eval()
    with torch.inference_mode():
        probabilities = head(torch.as_tensor(validation_vectors, device=device)).sigmoid().cpu().numpy()
    return head, probabilities


def run(args):
    if not (args.data_dir / "posters").is_dir():
        raise FileNotFoundError(args.data_dir / "posters")
    partitions, audit = load_partitions(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    encode = None
    config = {
        "branch": "poster", "smoke": args.smoke, "decode_only": args.decode_only,
        "seed": audit["seed"], "input_sha256": audit["sha256"], "data_dir": str(args.data_dir),
        "decode_batch_size": args.batch_size,
        "versions": {"python": sys.version.split()[0], "pillow": pillow_version, "numpy": np.__version__},
    }
    if not args.decode_only:
        import sklearn
        import torch
        import torchvision

        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Select a GPU runtime in Colab or pass --device cpu.")
        torch.manual_seed(audit["seed"])
        torch.set_num_threads(2)
        encode, dimensions, weights_url = frozen_backbone(args.device)
        config.update({
            "device": args.device, "device_name": torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
            "genres": audit["genres"], "threshold_grid": THRESHOLDS,
            "threshold_selection": "Highest validation macro F1, then closest to 0.5, then lower threshold.",
            "backbone": {"model": "ResNet18", "weights": "IMAGENET1K_V1", "url": weights_url,
                         "frozen": True, "eval_mode": True, "dimensions": dimensions},
            "head": {"model": "Linear", "epochs": args.epochs, "optimizer": "Adam", "learning_rate": 0.001,
                     "loss": "BCEWithLogitsLoss", "batch_size": 128},
        })
        config["versions"].update(torch=torch.__version__, torchvision=torchvision.__version__,
                                  scikit_learn=sklearn.__version__)

    decoded, statuses, batches, coverage = {}, [], {}, {}
    for partition, movies in partitions.items():
        rows, results, feature_batches, coverage[partition] = collect_posters(
            partition, movies, args.data_dir, args.batch_size, encode)
        decoded[partition] = rows
        statuses.extend(results)
        batches[partition] = feature_batches

    write_csv(args.output_dir / "poster_status.csv", STATUS_FIELDS, statuses)
    write_json(args.output_dir / "decode_summary.json", coverage)
    write_json(args.output_dir / "config.json", config)
    if args.decode_only:
        return

    if not decoded["train"] or not decoded["validation"]:
        raise ValueError("Training and validation both need decoded posters. See poster_status.csv.")

    vectors = {name: np.concatenate(parts) if parts else np.empty((0, dimensions), dtype=np.float32)
               for name, parts in batches.items()}
    genres = audit["genres"]
    train_labels = label_matrix(decoded["train"], genres)
    head, probabilities = train_genre_head(vectors["train"], vectors["validation"], train_labels,
                                          args.device, args.epochs, 128, audit["seed"])
    frequencies = np.broadcast_to(train_labels.mean(axis=0), probabilities.shape)
    head_metrics = validation_metrics(decoded["train"], decoded["validation"], genres, probabilities)
    baseline_metrics = validation_metrics(decoded["train"], decoded["validation"], genres, frequencies)
    exported = export_features(args.output_dir / "features.npz", partitions["catalog"], decoded["catalog"],
                               vectors["catalog"], dimensions)
    torch.save({"head_state_dict": head.cpu().state_dict(), "genres": genres,
                "threshold": head_metrics["threshold"]}, args.output_dir / "genre_head.pt")
    write_json(args.output_dir / "validation_metrics.json", {
        "smoke": args.smoke, "coverage": coverage, "features": exported,
        "validation": {"resnet18_linear_head": head_metrics, "genre_frequency": baseline_metrics},
    })
    print(f"Wrote poster features and validation metrics to {args.output_dir}")


def main():
    parser = branch_arguments(__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Extracted datasets folder containing posters/")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--decode-only", action="store_true", help="Check poster files without loading PyTorch")
    args = parser.parse_args()
    if args.batch_size < 1 or args.epochs < 1:
        parser.error("--batch-size and --epochs must be positive")
    run(args)


if __name__ == "__main__":
    main()
