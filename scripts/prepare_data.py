"""Build the unified metadata.csv and validate the dataset.

Usage:
    python scripts/prepare_data.py --config configs/default.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402
from src.data.build_metadata import build_metadata  # noqa: E402
from src.data.spectrum_io import crop_range, read_spectrum_csv  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402
from src.utils.paths import resolve_path  # noqa: E402

logger = get_logger()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    df = build_metadata(cfg)

    # Validate a sample spectrum and report cropped band count.
    sp = cfg.spectrum
    sample_path = resolve_path(df.iloc[0]["spectrum_path"])
    axis, intensity = read_spectrum_csv(
        sample_path,
        list(sp.csv_axis_column_candidates),
        list(sp.csv_value_column_candidates),
    )
    axis_c, _ = crop_range(axis, intensity, float(sp.range_min), float(sp.range_max))
    logger.info(
        "Sample spectrum: full=%d points, cropped[%s,%s]=%d bands",
        axis.shape[0],
        sp.range_min,
        sp.range_max,
        axis_c.shape[0],
    )
    logger.info("Done. Metadata rows: %d", len(df))


if __name__ == "__main__":
    main()
