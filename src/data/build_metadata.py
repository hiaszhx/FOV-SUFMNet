"""Scan the dataset directory and build a unified ``metadata.csv``.

Real layout::

    data/<class_dir>/<date>/<stem>.png
    data/<class_dir>/<date>/<stem>.csv

A sample is included when both the image and the spectrum CSV exist. Exact
filename-stem pairs are preferred. If enabled, CSVs without an exact image pair
can be paired to the nearest unused image in the same directory and acquisition
condition when their timestamps differ by only a small configured threshold.

Filename convention (best-effort parse, missing fields allowed)::

    BIRD_DOVE_600_090_3065_20260523_172021964
    UAV_Ph4P_400_270_1656_20260423_204708091
    [prefix, type, distance, angle, code, date, time]
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from ..config import Config
from ..utils.logging import get_logger
from ..utils.paths import ensure_parent, resolve_path

logger = get_logger()


def _parse_stem(stem: str) -> dict:
    """Best-effort parse of the filename stem into metadata fields."""
    parts = stem.split("_")
    info = {
        "distance": "",
        "angle": "",
        "code": "",
        "date": "",
        "time": "",
        "timestamp": "",
    }
    if len(parts) >= 7:
        info["distance"] = parts[2]
        info["angle"] = parts[3]
        info["code"] = parts[4]
        info["date"] = parts[5]
        info["time"] = parts[6]
        info["timestamp"] = f"{parts[5]}_{parts[6]}"
    elif len(parts) >= 2:
        # Unknown layout; keep what we can.
        info["timestamp"] = parts[-1]
    return info


def _pair_key_and_time_ms(stem: str) -> tuple[str, int | None]:
    """Return an acquisition key and time in milliseconds since midnight."""
    parts = stem.split("_")
    if len(parts) < 7:
        return stem, None

    key = "_".join(parts[:6])
    digits = "".join(ch for ch in parts[6] if ch.isdigit())
    if len(digits) < 6:
        return key, None

    hh = int(digits[0:2])
    mm = int(digits[2:4])
    ss = int(digits[4:6])
    ms = int(digits[6:9].ljust(3, "0")) if len(digits) > 6 else 0
    return key, ((hh * 60 + mm) * 60 + ss) * 1000 + ms


def _find_image(csv_path: Path, image_exts: Iterable[str]) -> Path | None:
    for ext in image_exts:
        cand = csv_path.with_suffix(ext)
        if cand.exists():
            return cand
    return None


def _iter_images(directory: Path, image_exts: Iterable[str]) -> list[Path]:
    suffixes = {ext.lower() for ext in image_exts}
    return sorted(
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in suffixes
    )


def _nearest_image(
    csv_path: Path,
    image_paths: Iterable[Path],
    used_images: set[Path],
    max_delta_ms: int,
) -> tuple[Path | None, int | None]:
    csv_key, csv_ms = _pair_key_and_time_ms(csv_path.stem)
    if csv_ms is None:
        return None, None

    best_path: Path | None = None
    best_delta: int | None = None
    for img_path in image_paths:
        if img_path in used_images:
            continue
        img_key, img_ms = _pair_key_and_time_ms(img_path.stem)
        if img_key != csv_key or img_ms is None:
            continue
        delta = abs(img_ms - csv_ms)
        if best_delta is None or delta < best_delta:
            best_path, best_delta = img_path, delta

    if best_path is not None and best_delta is not None and best_delta <= max_delta_ms:
        return best_path, best_delta
    return None, best_delta


def _make_row(
    data_root: Path,
    csv_path: Path,
    img_path: Path,
    label: str,
    label_id: int,
    dir_name: str,
    pair_mode: str,
    pair_delta_ms: int,
) -> dict:
    stem = csv_path.stem
    info = _parse_stem(stem)
    scene_id = csv_path.parent.name
    return {
        "sample_id": stem,
        "image_path": str(img_path.relative_to(data_root.parent)),
        "spectrum_path": str(csv_path.relative_to(data_root.parent)),
        "label": label,
        "label_id": label_id,
        "distance": info["distance"],
        "angle": info["angle"],
        "code": info["code"],
        "timestamp": info["timestamp"],
        "scene_id": scene_id,
        "class_dir": dir_name,
        "pair_mode": pair_mode,
        "pair_delta_ms": pair_delta_ms,
    }


def build_metadata(cfg: Config) -> pd.DataFrame:
    """Scan the data root, pair image+spectrum, and return a metadata DataFrame.

    The DataFrame is also written to ``cfg.data.metadata_csv``.
    """
    data_root = resolve_path(cfg.data.root)
    classes = list(cfg.data.classes)
    class_id = {name: i for i, name in enumerate(classes)}
    class_dir_map = dict(cfg.data.class_dir_map)
    image_exts = list(cfg.data.image_exts)
    spectrum_ext = cfg.data.spectrum_ext
    allow_nearest = bool(cfg.data.get("allow_nearest_timestamp_pairing", False))
    max_delta_ms = int(cfg.data.get("max_pair_time_delta_ms", 100))

    rows = []
    n_unpaired = 0
    n_nearest = 0
    n_unknown_class = 0

    for class_dir in sorted(p for p in data_root.iterdir() if p.is_dir()):
        dir_name = class_dir.name
        if dir_name not in class_dir_map:
            logger.warning("Skipping unmapped class dir: %s", dir_name)
            n_unknown_class += 1
            continue
        label = class_dir_map[dir_name]
        if label not in class_id:
            logger.warning("Class '%s' not in configured classes; skipping", label)
            continue
        label_id = class_id[label]

        by_parent: dict[Path, list[Path]] = {}
        csv_files = sorted(class_dir.rglob(f"*{spectrum_ext}"))
        for csv_path in csv_files:
            by_parent.setdefault(csv_path.parent, []).append(csv_path)

        for parent, parent_csvs in sorted(by_parent.items()):
            image_paths = _iter_images(parent, image_exts)
            used_images: set[Path] = set()
            pending: list[Path] = []

            for csv_path in parent_csvs:
                img_path = _find_image(csv_path, image_exts)
                if img_path is None:
                    pending.append(csv_path)
                    continue
                used_images.add(img_path)
                rows.append(
                    _make_row(
                        data_root,
                        csv_path,
                        img_path,
                        label,
                        label_id,
                        dir_name,
                        pair_mode="exact",
                        pair_delta_ms=0,
                    )
                )

            for csv_path in pending:
                img_path = None
                delta_ms = None
                if allow_nearest:
                    img_path, delta_ms = _nearest_image(
                        csv_path, image_paths, used_images, max_delta_ms
                    )
                if img_path is None:
                    n_unpaired += 1
                    logger.debug("No paired image for %s", csv_path.name)
                    continue
                used_images.add(img_path)
                n_nearest += 1
                rows.append(
                    _make_row(
                        data_root,
                        csv_path,
                        img_path,
                        label,
                        label_id,
                        dir_name,
                        pair_mode="nearest_timestamp",
                        pair_delta_ms=int(delta_ms or 0),
                    )
                )

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(
            f"No paired samples found under {data_root}. "
            "Check class_dir_map and that <stem>.png sits next to <stem>.csv."
        )
    df = df.sort_values("sample_id").reset_index(drop=True)

    out_path = ensure_parent(cfg.data.metadata_csv)
    df.to_csv(out_path, index=False)

    counts = df["label"].value_counts().to_dict()
    logger.info("Built metadata: %d paired samples -> %s", len(df), out_path)
    logger.info("Class counts: %s", counts)
    if n_nearest:
        logger.info(
            "%d samples paired by nearest timestamp within %d ms",
            n_nearest,
            max_delta_ms,
        )
    if n_unpaired:
        logger.warning("%d spectrum CSVs had no paired image (excluded)", n_unpaired)
    return df


def load_metadata(cfg: Config) -> pd.DataFrame:
    """Load an existing metadata CSV (building it if absent)."""
    path = resolve_path(cfg.data.metadata_csv)
    if not path.exists():
        return build_metadata(cfg)
    return pd.read_csv(path, dtype={"angle": str, "distance": str})
