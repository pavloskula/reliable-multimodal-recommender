"""Inspect a dataset archive and list optional cached files."""

import argparse
import csv
import io
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

CSV_NAMES = {
    "ratings.csv",
    "movies.csv",
    "links.csv",
    "train_metadata_full.csv",
    "ml_small_metadata_full.csv",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def inspect_archive(archive_path: Path) -> None:
    print(f"Dataset: {archive_path} ({archive_path.stat().st_size:,} bytes)")
    with ZipFile(archive_path) as archive:
        files = [entry for entry in archive.infolist() if not entry.is_dir()]
        print(f"Files in archive: {len(files):,}")
        paths = {entry.filename: PurePosixPath(entry.filename) for entry in files}
        image_counts = Counter(
            str(path.parent)
            for path in paths.values()
            if path.suffix.lower() in IMAGE_EXTENSIONS
        )

        for folder, count in sorted(image_counts.items()):
            print(f"Images in {folder}: {count:,}")
        if not image_counts:
            print("No poster image files found.")

        found = set()
        for entry in files:
            path = paths[entry.filename]
            if path.name not in CSV_NAMES:
                continue
            found.add(path.name)
            with archive.open(entry) as raw:
                with io.TextIOWrapper(raw, encoding="utf-8-sig") as source:
                    header = next(csv.reader(source), [])
            print(f"{entry.filename}: {', '.join(header) or '(empty header)'}")

        missing = CSV_NAMES - found
        if missing:
            print(f"Expected CSV names absent: {', '.join(sorted(missing))}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Local path to datasets.zip")
    parser.add_argument("cache", type=Path, nargs="*", help="Optional embedding paths")
    args = parser.parse_args()
    try:
        inspect_archive(args.archive.expanduser())
        for cache in args.cache:
            path = cache.expanduser()
            if path.is_file():
                print(f"Cache: {path} ({path.stat().st_size:,} bytes), contents unopened")
            else:
                print(f"Cache unavailable: {path}")
    except (OSError, BadZipFile, UnicodeError) as error:
        parser.exit(1, f"Inventory failed: {error}\n")


if __name__ == "__main__":
    main()
