"""Capture the local extension environment and exact source bytes."""

import platform
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from content_data import sha256, write_json


def record_run(output, inputs, sources, settings):
    output.mkdir(parents=True, exist_ok=False)
    snapshot = output / "source"
    snapshot.mkdir()
    for path in sources:
        shutil.copyfile(path, snapshot / Path(path).name)
    metadata = {
        "label": "exploratory", **settings, "command": shlex.join([sys.executable, "-B", *sys.argv]),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_sha256": {str(path): sha256(snapshot / Path(path).name) for path in sources},
        "input_sha256": {str(path): sha256(Path(path)) for path in inputs},
        "runtime": {"python": platform.python_version(), "platform": platform.platform(), "device": "cpu",
                    "torch": torch.__version__, "numpy": np.__version__, "threads": torch.get_num_threads()},
    }
    write_json(output / "config.json", metadata)
