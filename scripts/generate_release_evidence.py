#!/usr/bin/env python3
"""Generate plan-bound evidence for a Latency Predictor release rehearsal."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any


VERSION_PATTERN = re.compile(
    r"^v(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)"
    r"(?:-rc\.[1-9][0-9]*)?$"
)
SOURCE_SHA_PATTERN = re.compile(r"^[0-9a-f]{40}$")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
IMAGE_DIGEST_PATTERN = re.compile(r"^sha256:[0-9a-f]{64}$")
IMAGES = {
    "prediction": "ghcr.io/llm-d/llm-d-latency-predictor-prediction-server",
    "training": "ghcr.io/llm-d/llm-d-latency-predictor-training-server",
    "test": "ghcr.io/llm-d/llm-d-latency-predictor-test",
}


class EvidenceError(ValueError):
    """Raised when rehearsal evidence is invalid."""


def file_sha256(path: Path) -> str:
    """Return the lowercase SHA-256 digest for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def generate_evidence(
    *,
    repository: str,
    version: str,
    source_sha: str,
    plan_sha256: str,
    workflow_run_url: str,
    digests: dict[str, str],
    requirements: Path,
) -> dict[str, Any]:
    """Validate the rehearsal inputs and return central-contract evidence."""
    if repository != "llm-d/llm-d-latency-predictor":
        raise EvidenceError("unexpected repository")
    if not VERSION_PATTERN.fullmatch(version):
        raise EvidenceError("invalid release version")
    if not SOURCE_SHA_PATTERN.fullmatch(source_sha):
        raise EvidenceError("invalid source SHA")
    if not SHA256_PATTERN.fullmatch(plan_sha256):
        raise EvidenceError("invalid plan SHA-256")
    if not requirements.is_file():
        raise EvidenceError("requirements file is missing")

    artifacts = []
    for component, image in IMAGES.items():
        digest = digests.get(component, "")
        if digest and not IMAGE_DIGEST_PATTERN.fullmatch(digest):
            raise EvidenceError(f"{component} image has an invalid digest")
        artifacts.append(
            {
                "kind": "image",
                "name": f"{image}:{version}",
                "digest": digest or None,
                "platforms": ["linux/amd64", "linux/arm64"],
                "state": "built-not-published",
            }
        )

    dependency_lines = [
        line.strip()
        for line in requirements.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    return {
        "schema_version": 1,
        "repository": repository,
        "version": version,
        "source_sha": source_sha,
        "plan_sha256": plan_sha256,
        "mode": "dry-run",
        "published": False,
        "workflow_run_url": workflow_run_url,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "evidence_status": (
            "complete"
            if all(artifact["digest"] is not None for artifact in artifacts)
            else "partial"
        ),
        "artifacts": artifacts,
        "dependencies": {
            "format": "pip-requirements",
            "file": requirements.name,
            "digest": f"sha256:{file_sha256(requirements)}",
            "entries": dependency_lines,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--workflow-run-url", required=True)
    parser.add_argument("--prediction-digest", default="")
    parser.add_argument("--training-digest", default="")
    parser.add_argument("--test-digest", default="")
    parser.add_argument("--requirements", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        evidence = generate_evidence(
            repository=args.repository,
            version=args.version,
            source_sha=args.source_sha,
            plan_sha256=args.plan_sha256,
            workflow_run_url=args.workflow_run_url,
            digests={
                "prediction": args.prediction_digest,
                "training": args.training_digest,
                "test": args.test_digest,
            },
            requirements=args.requirements,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(evidence, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    except (EvidenceError, OSError) as error:
        print(f"error: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
