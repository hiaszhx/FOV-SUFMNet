"""One-click runner: execute the full experiment suite and summarize results.

Runs (in order, each as an isolated subprocess so one failure does not abort
the rest):
    prepare_data -> train_main -> run_baselines -> all ablations -> [CV]
then consolidates every ``outputs/tables/*.csv`` into a single Markdown summary.

Usage:
    python scripts/run_all.py --config configs/default.yaml
    python scripts/run_all.py --num-seeds 1            # quick smoke run
    python scripts/run_all.py --with-cv                # also run 5-fold CV
    python scripts/run_all.py --summary-only           # just rebuild the summary
    python scripts/run_all.py --skip-baselines --skip-ablations
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402
from src.utils.paths import ensure_dir, resolve_path  # noqa: E402

logger = get_logger()

ABLATIONS = [
    "run_ablation_roi",
    "run_ablation_band",
    "run_ablation_unmixing",
    "run_ablation_fusion",
    "run_ablation_modality",
    "run_ablation_augment",
]

# (title, csv filename) consumed by the summary step.
SUMMARY_TABLES = [
    ("Main model (per-seed + mean+/-std)", "main_results.csv"),
    ("Efficiency (params / FLOPs / latency)", "efficiency.csv"),
    ("Baselines", "baselines.csv"),
    ("Ablation - ROI size", "ablation_roi.csv"),
    ("Ablation - Band selection", "ablation_band.csv"),
    ("Ablation - Unmixing", "ablation_unmixing.csv"),
    ("Ablation - Fusion", "ablation_fusion.csv"),
    ("Ablation - Modality", "ablation_modality.csv"),
    ("Ablation - Augmentation", "ablation_augment.csv"),
    ("Cross-validation (5-fold)", "cv_results.csv"),
    ("Eval (from checkpoint)", "eval_main.csv"),
]


def _run(name: str, cmd: list[str]) -> tuple[str, bool, float]:
    logger.info("=" * 60)
    logger.info("运行: %s", name)
    logger.info("命令: %s", " ".join(cmd))
    start = time.time()
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    elapsed = time.time() - start
    ok = result.returncode == 0
    status = "OK" if ok else f"FAILED(code={result.returncode})"
    logger.info("完成: %s | %s | 用时 %.1fs", name, status, elapsed)
    return name, ok, elapsed


def build_steps(args) -> list[tuple[str, list[str]]]:
    py = sys.executable
    cfg = ["--config", args.config]
    seeds = ["--num-seeds", str(args.num_seeds)] if args.num_seeds is not None else []
    steps: list[tuple[str, list[str]]] = []

    if not args.skip_prepare:
        steps.append(("prepare_data", [py, "scripts/prepare_data.py", *cfg]))
    if not args.skip_train:
        train_cmd = [py, "scripts/train_main.py", *cfg, *seeds]
        if args.save_checkpoints:
            train_cmd.append("--save-checkpoints")
        if args.no_visualize:
            train_cmd.append("--no-visualize")
        steps.append(("train_main", train_cmd))
    if not args.skip_baselines:
        steps.append(("run_baselines", [py, "scripts/run_baselines.py", *cfg, *seeds]))
    if not args.skip_ablations:
        for mod in ABLATIONS:
            steps.append((mod, [py, "-m", f"src.experiments.{mod}", *cfg, *seeds]))
    if args.with_cv:
        steps.append(("run_cv", [py, "scripts/run_cv.py", *cfg]))
    return steps


def summarize(cfg) -> Path:
    tables_dir = Path(resolve_path(cfg.output.tables))
    ensure_dir(tables_dir)
    lines = ["# FOV-SUFMNet 实验结果汇总", ""]
    lines.append(f"生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")

    found_any = False
    for title, fname in SUMMARY_TABLES:
        path = tables_dir / fname
        lines.append(f"## {title}")
        if path.exists():
            try:
                df = pd.read_csv(path)
                try:
                    table_md = df.to_markdown(index=False)
                except Exception:
                    table_md = "```\n" + df.to_string(index=False) + "\n```"
                lines.append("")
                lines.append(table_md)
                found_any = True
            except Exception as exc:  # pragma: no cover
                lines.append(f"\n(读取失败: {exc})")
        else:
            lines.append("\n(未生成 — 对应实验未运行)")
        lines.append("")

    out_path = tables_dir / "SUMMARY.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("结果汇总已写入: %s", out_path)
    if not found_any:
        logger.warning("没有找到任何结果表，请先运行实验。")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--num-seeds", type=int, default=None)
    parser.add_argument("--skip-prepare", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--skip-ablations", action="store_true")
    parser.add_argument("--with-cv", action="store_true", help="also run 5-fold CV")
    parser.add_argument("--save-checkpoints", action="store_true")
    parser.add_argument("--no-visualize", action="store_true")
    parser.add_argument(
        "--summary-only", action="store_true", help="only rebuild SUMMARY.md"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.summary_only:
        summarize(cfg)
        return

    steps = build_steps(args)
    logger.info("一键全跑: 共 %d 个步骤", len(steps))
    report = []
    total_start = time.time()
    for i, (name, cmd) in enumerate(steps, 1):
        logger.info("步骤进度: 第 %d/%d 步", i, len(steps))
        report.append(_run(name, cmd))

    logger.info("=" * 60)
    logger.info("全部步骤完成，用时 %.1fs:", time.time() - total_start)
    for name, ok, elapsed in report:
        logger.info("  %-22s %-12s %.1fs", name, "OK" if ok else "FAILED", elapsed)

    summarize(cfg)


if __name__ == "__main__":
    main()
