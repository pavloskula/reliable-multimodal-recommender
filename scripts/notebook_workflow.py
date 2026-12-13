"""Run explicitly selected notebook stages in an isolated output directory."""

import ast
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

from content_data import sha256, write_json


def fingerprint(path):
    if path.is_file():
        return sha256(path)
    digest = hashlib.sha256()
    for member in sorted(p for p in path.rglob("*") if p.is_file()):
        digest.update(str(member.relative_to(path)).encode() + b"\0" + bytes.fromhex(sha256(member)))
    return digest.hexdigest()


CORE_STAGES = {"data", "encoder-audit", "original-poster", "text", "baselines", "original-graphsage"}
SNAPSHOT_STAGES = {"e1", "e2", "e3", "e4", "e5", "e6", "e7-downstream", "e9"}
SMOKE_STAGES = {"tests", "data", "encoder-audit", "text", "original-poster", "e7-encoder"}


def validate_selection(mode, stages):
    stages = set(stages)
    if mode == "review":
        return
    unknown = stages - CORE_STAGES - SNAPSHOT_STAGES - {"tests", "e7-encoder"}
    if unknown:
        raise ValueError(f"Unknown notebook stages: {sorted(unknown)}")
    if mode == "smoke" and stages - SMOKE_STAGES:
        raise ValueError("Smoke stages must support fixtures or small exports. GraphSAGE verify-only uses full mode.")
    if mode != "smoke" and "tests" in stages:
        raise ValueError("Select tests in smoke mode")
    if stages & CORE_STAGES and stages & SNAPSHOT_STAGES:
        raise ValueError("Run core reproduction separately from fixed-snapshot extensions")
    if "e1" in stages and stages & {"e2", "e5", "e6", "e7-downstream"} or "e2" in stages and stages & {"e5", "e7-downstream"}:
        raise ValueError("Extension replays consume approved E1/E2 artifacts. Select their regeneration separately.")


class Workflow:
    def __init__(self, root, mode, run_id, python, stages, allow_fits=False):
        if mode not in {"review", "smoke", "resume", "full"}:
            raise ValueError(f"Unknown notebook mode: {mode}")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run_id):
            raise ValueError("Use a simple notebook run ID")
        self.root, self.mode, self.python = root.resolve(), mode, str(python)
        self.base = self.root / "outputs/notebook_runs" / run_id
        self.stages, self.allow_fits = set(stages), allow_fits

    def enabled(self, stage):
        return self.mode != "review" and stage in self.stages

    def run(self, stage, script, arguments=(), inputs=(), *, smoke_args=(), training=False, native_resume=False):
        if not self.enabled(stage):
            return None
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", stage):
            raise ValueError("Use a simple notebook stage name")
        if self.mode == "smoke" and training and not smoke_args:
            raise ValueError(f"{stage} has no small fit. Use a selected full run if approved.")
        source = (self.root / "scripts" / script).resolve()
        if source.parent != self.root / "scripts" or source.name == "final_evaluation.py" or not source.is_file():
            raise ValueError("The historical held-out runner is outside notebook execution")
        files = [Path(path).resolve() for path in inputs]
        for path in files:
            if not (path.is_file() or path.is_dir()):
                raise FileNotFoundError(f"{stage} requires {path}")
        output = self.base / stage
        if not output.resolve().is_relative_to((self.root / "outputs/notebook_runs").resolve()):
            raise ValueError("Notebook outputs must remain under outputs/notebook_runs")
        args = [self.python, "-B", f"scripts/{source.name}", *map(str, arguments), "--output-dir", str(output)]
        if self.mode == "smoke":
            args += list(smoke_args)
        version_code = ("import importlib.metadata as m, json, platform; "
                        "print(json.dumps([platform.python_version(), platform.platform(), "
                        "sorted((d.metadata['Name'], d.version) for d in m.distributions() if d.metadata['Name'])]))")
        runtime = json.loads(subprocess.check_output([self.python, "-B", "-c", version_code], cwd=self.root, text=True))
        environment = {key: os.environ.get(key) for key in ("CUBLAS_WORKSPACE_CONFIG", "CUDA_VISIBLE_DEVICES",
                       "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "PYTHONHASHSEED", "TORCH_HOME")}
        request = {"command": args, "runtime": runtime, "environment": environment, "inputs": {str(path): fingerprint(path) for path in files},
                   "source": {p.name: sha256(p) for p in sorted((self.root / "scripts").glob("*.py"))}}
        self.base.mkdir(parents=True, exist_ok=True)
        request_path = self.base / f"{stage}_request.json"
        receipt = output / "notebook_receipt.json"
        if self.mode == "resume" and request_path.is_file():
            if json.loads(request_path.read_text()) != request:
                raise ValueError(f"Input, configuration or source changed for {stage}. Use a fresh run ID.")
            if receipt.is_file():
                expected = json.loads(receipt.read_text())
                found = {str(p.relative_to(output)) for p in output.rglob("*") if p.is_file() and p != receipt}
                if set(expected) != found:
                    raise ValueError(f"Artifact list changed since {stage} completed")
                for name, digest in expected.items():
                    artifact = output / name
                    if not artifact.is_file() or sha256(artifact) != digest:
                        raise ValueError(f"Artifact changed since {stage} completed: {artifact}")
                print(f"Verified and reused {stage} from {output.relative_to(self.root)}")
                return output
            if output.exists() and not native_resume:
                raise ValueError(f"{stage} left a partial output. Preserve it and use a fresh run ID.")
        elif request_path.exists() or output.exists():
            raise FileExistsError(f"{stage} already started. Use resume or a fresh run ID.")
        if training and not self.allow_fits:
            raise ValueError(f"Explicitly opt in to fitting before running {stage}")
        if not request_path.exists():
            write_json(request_path, request)
        subprocess.run(args, cwd=self.root, check=True)
        artifacts = {str(p.relative_to(output)): sha256(p) for p in sorted(output.rglob("*")) if p.is_file()}
        if not artifacts:
            raise ValueError(f"{stage} produced no artifacts")
        write_json(receipt, artifacts)
        print(f"New {stage} artifacts in {output.relative_to(self.root)}")
        return output


def source_excerpt(path, names):
    """Read small implementation excerpts without importing model dependencies."""
    source = path.read_text(encoding="utf-8")
    matches = {node.name: ast.get_source_segment(source, node) for node in ast.walk(ast.parse(source))
               if isinstance(node, ast.FunctionDef) and node.name in names}
    return "\n\n".join(matches[name] for name in names)
