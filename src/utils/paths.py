"""Path helpers and device selection."""
from __future__ import annotations

from pathlib import Path


def project_root() -> Path:
    """Return the project root (two levels up from this file)."""
    return Path(__file__).resolve().parents[2]


def resolve_path(path: str | Path) -> Path:
    """Resolve ``path`` relative to the project root if it is not absolute."""
    p = Path(path)
    if p.is_absolute():
        return p
    return (project_root() / p).resolve()


def ensure_dir(path: str | Path) -> Path:
    """Create ``path`` (as a directory) if needed and return it."""
    p = resolve_path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def ensure_parent(path: str | Path) -> Path:
    """Ensure the parent directory of a file path exists; return the file path."""
    p = resolve_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def checkpoint_suffix(checkpoint: dict) -> str:
    """Match the split and preprocessor to legacy folds or tagged standard runs."""
    if checkpoint.get("fold") is not None:
        return f"_fold{int(checkpoint['fold'])}"
    tag = checkpoint.get("artifact_tag", "")
    return f"_{tag}" if tag else ""


def select_device(requested: str = "auto") -> str:
    """Resolve a device string. ``auto`` -> cuda if available else cpu."""
    try:
        import torch

        if requested == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if requested.startswith("cuda") and not torch.cuda.is_available():
            return "cpu"
        return requested
    except Exception:  # pragma: no cover
        return "cpu"
