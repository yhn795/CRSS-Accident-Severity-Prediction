"""Shared result paths and portable checksums for the modeling notebooks."""

import hashlib
import os
from pathlib import Path


def run_results_dir(project_dir):
    """Resolve a run directory relative to the project, even from notebooks/."""
    override = os.environ.get("CRSS_RUN_DIR") or "results"
    return (project_dir / override).resolve()


def text_sha256(path):
    """Hash UTF-8 text with LF line endings on every operating system."""
    return hashlib.sha256(Path(path).read_text(encoding="utf-8").encode("utf-8")).hexdigest()
