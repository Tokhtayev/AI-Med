"""Validated release metadata and trusted, version-matched model loading."""

import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from aimed.datasets import sha256

ROOT = Path(__file__).resolve().parents[1]


def release_files(key, root=ROOT):
    folder = root / "artifacts" / key
    return folder / "release.json", folder / "pipeline.joblib"


def read_release(key, root=ROOT):
    metadata, artifact = release_files(key, root)
    if not metadata.is_file() or not artifact.is_file():
        return None
    report = json.loads(metadata.read_text(encoding="utf-8"))
    if (
        report.get("module") != key
        or report.get("format") != 1
        or report.get("scikit_learn") != sklearn.__version__
        or report.get("artifact_sha256") != sha256(artifact)
    ):
        raise ValueError("Release metadata does not match its artifact or runtime.")
    return report


def load_pipeline(key, artifact_sha256, root=ROOT):
    _, artifact = release_files(key, root)
    if sha256(artifact) != artifact_sha256:
        raise ValueError("Artifact checksum mismatch.")
    # Only load artifacts produced locally or committed by trusted maintainers.
    return joblib.load(artifact)


def predict_class(pipeline, values, features, threshold=0.5):
    row = pd.DataFrame([values], columns=features, dtype=float)
    return int(pipeline.predict_proba(row)[0, 1] >= threshold)
