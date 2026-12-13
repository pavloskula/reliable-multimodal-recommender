"""Verify historical artifacts locally and frozen code at its Git reference."""

import argparse
import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path

from content_data import sha256


HISTORICAL_REF = "frozen-heldout-v1"
FROZEN_DIR = Path("outputs/graphsage/test")


def verify_frozen(record_dir, ref):
    record_path = record_dir / "frozen_run.json"
    frozen = json.loads(record_path.read_text(encoding="utf-8"))
    started = json.loads((record_dir / "score_started.json").read_text(encoding="utf-8"))
    commit = subprocess.check_output(["git", "rev-parse", "--verify", f"{ref}^{{commit}}"], text=True).strip()
    for name, entry in frozen["files"].items():
        path = entry["path"]
        if name.startswith("code_") or name == "protocol":
            source = subprocess.check_output(["git", "show", f"{commit}:{path}"])
            actual = hashlib.sha256(source).hexdigest()
        else:
            actual = sha256(Path(path))
        if actual != entry["sha256"]:
            raise ValueError(f"Frozen input hash mismatch: {path}")
    digest = sha256(record_path)
    if (digest != started["frozen_sha256"]
            or datetime.fromisoformat(frozen["frozen_at_utc"]) >= datetime.fromisoformat(started["started_at_utc"])):
        raise ValueError("Held-out scoring marker does not match the pre-score freeze")
    return commit, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-dir", type=Path, default=FROZEN_DIR)
    parser.add_argument("--ref", default=HISTORICAL_REF)
    args = parser.parse_args()
    commit, digest = verify_frozen(args.record_dir, args.ref)
    print(f"Verified frozen artifacts and source at {commit}\nFrozen record SHA-256 {digest}")


if __name__ == "__main__":
    main()
