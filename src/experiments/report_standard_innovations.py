"""Recompute paired paper tables from frozen held-out predictions."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.flop_counter import FlopCounterMode
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import load_config
from src.experiments.run_ablation_innovations import ARMS, SEEDS
from src.features.pipeline import PreprocessPipeline, _RAW_CACHE
from src.interpret.standard_physics import decomposition_figure, gate_figure
from src.models.build import build_model
from src.train.datamodule import build_dataset, make_splits
from src.train.inference import calibrated_probability, model_inputs
from src.train.metrics import compute_metrics, plot_confusion_matrix
from src.utils.paths import resolve_path, select_device

METRICS = ["accuracy", "precision", "recall", "macro_f1", "auc"]
ARM_NAMES = {"baseline": "标准流基线", "spectral": "仅光谱分解", "gate": "仅物理门控", "full": "完整模型"}
BEGIN = "<!-- standard-innovation-results -->"
END = "<!-- /standard-innovation-results -->"


def scored(frame, classes, prefix):
    p = frame[[prefix + c for c in classes]].to_numpy()
    m = compute_metrics(frame.y_true, p.argmax(1), p, len(classes))
    cm = np.array(m.pop("confusion_matrix"))
    for i, cls in enumerate(classes):
        m["recall_" + cls] = cm[i, i] / cm[i].sum()
    return m, cm


def read_predictions(run, expected, classes, seed):
    marker = json.loads((run / "complete.json").read_text())
    checkpoint = run / "checkpoints" / f"best_macro_f1_seed{seed}.pth"
    if marker["checkpoint_sha256"] != hashlib.sha256(checkpoint.read_bytes()).hexdigest():
        raise ValueError(f"checkpoint integrity mismatch: {run}")
    frame = pd.read_csv(run / "tables" / f"main_predictions_seed{seed}.csv")
    if frame.sample_id.tolist() != expected.sample_id.tolist() or not np.array_equal(frame.y_true, expected.label_id):
        raise ValueError(f"prediction identity or label mismatch: {run}")
    deep, prior, final = [frame[[prefix+c for c in classes]].to_numpy() for prefix in ("deep_prob_", "prior_prob_", "prob_")]
    alpha = marker["alpha"]
    prior = np.clip(prior, 1e-6, 1)
    recomputed = alpha * deep + (1-alpha) * prior / prior.sum(1, keepdims=True)
    np.testing.assert_allclose(frame.prior_alpha, alpha)
    np.testing.assert_allclose(recomputed / recomputed.sum(1, keepdims=True), final, atol=1e-6)
    np.testing.assert_array_equal(final.argmax(1), frame.y_pred)
    return frame.assign(seed=seed)


def audit_date_fold(folder, cohort, date):
    remaining = cohort[cohort.scene_id != date]
    expected = set(remaining.sample_id)
    validation_ids = []
    for inner in range(3):
        part = folder / "inner" / str(inner)
        train, val = [pd.read_csv(part / name) for name in ("train.csv", "val.csv")]
        if set(train.scene_id) & set(val.scene_id) or set(train.sample_id) | set(val.sample_id) != expected:
            raise ValueError(f"invalid inner acquisition-date partition: {part}")
        validation_ids.extend(val.sample_id.tolist())
    if len(validation_ids) != len(expected) or set(validation_ids) != expected:
        raise ValueError(f"inner validation coverage mismatch: {folder}")
    for seed in SEEDS:
        train = pd.read_csv(folder / str(seed) / "cache" / f"split_train_seed{seed}.csv")
        if set(train.sample_id) != expected or len(train) != len(expected):
            raise ValueError(f"outer refit did not use the other five dates: {folder}")


def efficiency(run, seed, out, arm, draw=False):
    cfg = load_config(run / "config.yaml")
    device = select_device(cfg.project.device)
    pipe = PreprocessPipeline.load(Path(cfg.output.cache) / f"pipeline_seed{seed}.joblib")
    rows = pd.read_csv(Path(cfg.output.cache) / f"split_test_seed{seed}.csv")
    model = build_model(cfg, pipe.spectrum_dim, pipe.abundance_dim, pipe.spectral_prior_dim)
    ckpt = torch.load(Path(cfg.output.checkpoints) / f"best_macro_f1_seed{seed}.pth", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    if draw:
        decomposition_figure(cfg, model, pipe, rows, out)
    inputs = model_inputs(model, build_dataset(cfg, rows.iloc[:1], pipe, train=False)[0], device, single=True)
    def synchronize():
        if device.startswith("cuda"):
            torch.cuda.synchronize()
    with torch.no_grad():
        old_fastpath = torch.backends.mha.get_fastpath_enabled()
        try:
            torch.backends.mha.set_fastpath_enabled(False)
            with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as counter:
                model(**inputs)
            flops = counter.get_total_flops()
        finally:
            torch.backends.mha.set_fastpath_enabled(old_fastpath)
        times, total_times = [], []
        for i in range(-10, 30):
            synchronize()
            start = time.perf_counter()
            model(**inputs)
            synchronize()
            if i >= 0:
                times.append((time.perf_counter() - start) * 1000)
            row = rows.iloc[[i % len(rows)]]
            _RAW_CACHE.pop(str(resolve_path(row.iloc[0].spectrum_path)), None)
            start = time.perf_counter()
            sample = build_dataset(cfg, row, pipe, train=False)[0]
            kwargs = model_inputs(model, sample, device, single=True)
            calibrated_probability(model(**kwargs).softmax(1), kwargs["spectral_prior"], ckpt["prior_alpha"]).cpu()
            synchronize()
            if i >= 0:
                total_times.append((time.perf_counter() - start) * 1000)
    return dict(arm=arm, params=sum(p.numel() for p in model.parameters()), flops=flops,
                network_ms=np.median(times), end_to_end_ms=np.median(total_times),
                device=torch.cuda.get_device_name() if device.startswith("cuda") else platform.processor(),
                torch_version=torch.__version__, python=platform.python_version(), repeats=30)


def markdown(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers),
                      *["| " + " | ".join(map(str, row)) + " |" for row in rows]])


def report(root, log_path=None):
    cfg = load_config(root / "protocol.yaml")
    cohort = pd.read_csv(root / "cohort.csv", dtype={"angle": str, "distance": str})
    for kind in ("image", "spectrum"):
        for path, digest in zip(cohort[kind + "_path"], cohort[kind + "_sha256"]):
            if hashlib.sha256(resolve_path(path).read_bytes()).hexdigest() != digest:
                raise ValueError(f"raw file changed since cohort freeze: {path}")
    classes = cfg.data.classes
    out = root / "report"
    out.mkdir(exist_ok=True)
    summary, daily, resources, cm_rows, coverage = [], [], [], [], []
    baseline_priors = {}
    for arm in ARMS:
        full_predictions = []
        for protocol in ("random", "nested"):
            for seed in SEEDS:
                if protocol == "random":
                    run = root / protocol / arm / str(seed)
                    expected = make_splits(cfg, cohort, seed)["test"]
                    frame = read_predictions(run, expected, classes, seed)
                else:
                    dates = []
                    for date, expected in cohort.groupby("scene_id"):
                        run = root / protocol / str(date) / arm / str(seed)
                        if seed == 42:
                            audit_date_fold(run.parent, cohort, date)
                        fold = read_predictions(run, expected, classes, seed)
                        metrics, _ = scored(fold, classes, "prob_")
                        daily.append(dict(arm=arm, date=date, seed=seed, n=len(fold),
                                          alpha=float(fold.prior_alpha.iloc[0]), **metrics))
                        dates.append(fold)
                        if arm == "full" and seed == 42:
                            checkpoint = torch.load(run / "checkpoints" / "best_macro_f1_seed42.pth",
                                                    map_location="cpu", weights_only=False)
                            order = checkpoint["model_state"]["spectral_encoder.phys_stem.orders"]
                            coverage.append(dict(date=date, bands=len(order), slope=int((order >= 1).sum()),
                                                 curvature=int((order >= 2).sum())))
                    frame = pd.concat(dates, ignore_index=True)
                    if len(frame) != len(cohort) or not frame.sample_id.is_unique:
                        raise ValueError("each sample must have exactly one outer prediction per seed")
                    if arm == "full":
                        full_predictions.append(frame)
                priors = frame.set_index("sample_id")[[f"prior_prob_{c}" for c in classes]].sort_index()
                if arm == "baseline":
                    baseline_priors[protocol, seed] = priors
                else:
                    pd.testing.assert_frame_equal(priors, baseline_priors[protocol, seed],
                                                  check_exact=False, atol=1e-7, rtol=0)
                for output, prefix in (("deployed", "prob_"), ("network", "deep_prob_"), ("prior", "prior_prob_")):
                    metrics, cm = scored(frame, classes, prefix)
                    summary.append(dict(protocol=protocol, arm=arm, seed=seed, output=output, n=len(frame), **metrics))
                    if output == "deployed":
                        cm_rows.extend(dict(protocol=protocol, arm=arm, seed=seed, truth=classes[i],
                                            prediction=classes[j], count=int(cm[i,j]))
                                       for i in range(len(classes)) for j in range(len(classes)))
                        if protocol == "nested" and seed == 42:
                            plot_confusion_matrix(cm, classes, out / f"confusion_{arm}.png", f"{arm}, seed 42")
        first = root / "nested" / str(min(cohort.scene_id)) / arm / "42"
        resources.append(efficiency(first, 42, out, arm, draw=(arm=="full")))
        if full_predictions:
            gate_figure(pd.concat(full_predictions), out).to_csv(out / "gate_correlations.csv", index=False)
    scores = pd.DataFrame(summary)
    scores.to_csv(out / "scores_by_seed.csv", index=False)
    date_scores = pd.DataFrame(daily)
    date_scores.to_csv(out / "scores_by_date.csv", index=False)
    pd.DataFrame(cm_rows).to_csv(out / "confusion_by_seed.csv", index=False)
    coverage = pd.DataFrame(coverage)
    coverage.to_csv(out / "derivative_coverage.csv", index=False)
    perf = pd.DataFrame(resources).set_index("arm")
    perf.to_csv(out / "efficiency.csv")
    environment = {"python": platform.python_version(), "platform": platform.platform(),
                   "cpu": platform.processor(), "torch_cpu_threads": torch.get_num_threads(),
                   "device": perf.device.iloc[0], "cuda": torch.version.cuda,
                   "packages": {pkg: importlib.metadata.version(pkg) for pkg in
                                ("torch", "numpy", "scipy", "scikit-learn", "pandas", "onnx", "onnxruntime")},
                   "cohort_sha256": hashlib.sha256((root/"cohort.csv").read_bytes()).hexdigest()}
    if os.name == "nt":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as cpu_key:
                environment["cpu"] = winreg.QueryValueEx(cpu_key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    (out / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    deployed = scores[scores.output == "deployed"]
    wide = deployed.pivot(index=["protocol", "seed"], columns="arm", values="macro_f1")
    diff = (wide.full - wide.baseline).rename("paired_delta_macro_f1")
    paired = diff.to_frame()
    paired["spectral_minus_baseline"] = wide.spectral - wide.baseline
    paired["gate_minus_baseline"] = wide.gate - wide.baseline
    paired["interaction"] = wide.full - wide.spectral - wide.gate + wide.baseline
    paired.to_csv(out / "paired_differences.csv")
    if log_path is None:
        return
    paragraphs = []
    for protocol, title in (("nested", "按日期嵌套验证"), ("random", "分层随机开发集")):
        items = []
        headers = ["组别", "Accuracy (%)", "Macro-P (%)", "Macro-R (%)", "Macro-F1 (%)", "ROC-AUC × 100"]
        if protocol == "nested":
            headers.extend(["网络参数", "网络 GFLOPs", "网络 ms", "端到端 ms"])
        for arm in ARMS:
            sub = deployed[(deployed.protocol == protocol) & (deployed.arm == arm)]
            cells = [f"{100*sub[k].mean():.2f} ± {100*sub[k].std():.2f}" for k in METRICS]
            if protocol == "nested":
                resource = perf.loc[arm]
                cells.extend([f"{resource['params']:,}", f"{resource.flops/1e9:.4f}",
                              f"{resource.network_ms:.2f}", f"{resource.end_to_end_ms:.2f}"])
            items.append([ARM_NAMES[arm], *cells])
        paragraphs += ["### " + title, markdown(headers, items)]
        d = diff.loc[protocol] * 100
        paragraphs.append(f"完整模型减基线的配对 Macro-F1 差为 {d.mean():+.2f} ± {d.std():.2f} 个百分点。")
        if protocol == "nested":
            paragraphs.append("三个种子各自在相同 309 个样本上的差值为 " + "、".join(
                f"{seed}（{value:+.2f}）" for seed, value in d.items()) + " 个百分点。")
        effects = paired.loc[protocol].mean() * 100
        paragraphs.append(f"单独加入光谱分解和物理门控的平均差值分别为 {effects.spectral_minus_baseline:+.2f} 和 "
                          f"{effects.gate_minus_baseline:+.2f} 个百分点。两因素交互差（联合−光谱−门控+基线）"
                          f"为 {effects.interaction:+.2f} 个百分点。")
    day_table = date_scores.pivot_table(index="date", columns="arm", values="macro_f1")
    counts = cohort.groupby(["scene_id", "label"]).size().unstack(fill_value=0)
    paragraphs += ["### 各留出日期的 Macro-F1（三种子均值，%）",
                   markdown(["日期", *[f"{c} 样本数" for c in classes], *[ARM_NAMES[a] for a in ARMS], "完整−基线 (pp)"], [
                       [date, *[int(counts.loc[date, c]) for c in classes], *[f"{100*row[a]:.2f}" for a in ARMS],
                        f"{100*(row.full-row.baseline):+.2f}"] for date, row in day_table.iterrows()])]
    deltas = day_table.full - day_table.baseline
    paragraphs.append(f"完整模型在 {int((deltas > 0).sum())}/6 个日期的平均 Macro-F1 高于基线，"
                      f"{int((deltas < 0).sum())}/6 个日期低于基线。各日差值范围为 "
                      f"{100*deltas.min():+.2f} 至 {100*deltas.max():+.2f} 个百分点。")
    paragraphs += ["### 计算量与延迟的测量口径"]
    paragraphs.append(f"GPU 为 {perf.iloc[0].device}，CPU 为 {environment['cpu']}。每组使用首个外层日期的种子 42 模型。"
                      "网络前向和端到端均以 batch=1 预热 10 次，报告其后 30 次的中位数。"
                      "端到端计时包含原始 CSV 和图像读取、NNLS、树先验、网络及校准。网络 FLOPs 按 PyTorch FlopCounterMode 已支持算子计数，乘加计两次，不含森林。")
    correlations = pd.read_csv(out / "gate_correlations.csv")
    paragraphs += ["### 概率校准前后的贡献",
        markdown(["组别", "网络 Macro-F1 (%)", "先验 Macro-F1 (%)", "最终 Macro-F1 (%)"], [
            [ARM_NAMES[arm], *[f"{100*scores.loc[(scores.arm == arm) & (scores.protocol == 'nested') & (scores.output == key), 'macro_f1'].mean():.2f}"
                    for key in ("network", "prior", "deployed")]] for arm in ARMS])]
    full_alpha = date_scores.loc[(date_scores.arm == "full") & (date_scores.seed == 42)].sort_values("date")
    paragraphs.append("完整模型各留出日期对应的网络概率系数 α 为 " + "、".join(
        f"{int(row.date)}（{row.alpha:.1f}）" for row in full_alpha.itertuples()
    ) + "。同一留出日期的三个重训种子共享这项内层验证选择。")
    paragraphs += ["### 各类召回率",
        markdown(["组别", *[c + " (%)" for c in classes]], [
            [ARM_NAMES[arm], *[f"{100*deployed.loc[(deployed.arm == arm) & (deployed.protocol == 'nested'), 'recall_'+c].mean():.2f}"
                    for c in classes]] for arm in ARMS])]
    paragraphs += ["### 门控与物理指标", markdown(["指标","模态权重","种子","Spearman ρ"], [
        [r.cue, r.gate, r.seed, f"{r.spearman_rho:.3f}"] for r in correlations.itertuples()])]
    scr_rho = correlations.loc[correlations.cue == "scr", "spearman_rho"]
    residual_rho = correlations.loc[correlations.cue == "nmf_residual", "spearman_rho"]
    paragraphs.append(f"低图像 SCR 对应较高光谱权重的预期负相关出现在 {int((scr_rho < 0).sum())}/3 个种子中。"
                      f"高光谱重构残差对应较高图像权重的预期正相关出现在 {int((residual_rho > 0).sum())}/3 个种子中。")
    if (residual_rho < 0).all():
        paragraphs.append("三个种子中，较高的 NMF 重构残差均与较低的图像门控权重相关，方向与预设假说相反。")
    paragraphs.append(f"六个外层训练折中，可求一阶导数的波段数为 {coverage.slope.min()}–{coverage.slope.max()}/660，"
                      f"可求二阶导数的波段数为 {coverage.curvature.min()}–{coverage.curvature.max()}/660。")
    paragraphs.append("各日期均来自本次六天采集。汇总相关系数包含六个分别训练的外层模型，逐日期相关系数可用于检查组间偏移。相关量描述交互后 token 的门控，外部设备和新目标类型的泛化仍需独立采集验证。")
    paper = wide.loc["nested"].mean() * 100
    dev = wide.loc["random"].mean() * 100
    paragraphs += ["### 论文结论", f"留一日期时，完整模型 Macro-F1 为 {paper.full:.2f}%，标准流基线为 {paper.baseline:.2f}%。"
                   f"同一冻结样本清单在随机开发划分上得到的完整模型 Macro-F1 为 {dev.full:.2f}%，"
                   f"两种协议相差 {abs(dev.full-paper.full):.2f} 个百分点。"
                   "六个日期是本研究可检验的采集条件，表中三种子标准差只量化训练随机性的影响。"]
    if (diff.loc["nested"] <= 0).all():
        paragraphs.append("完整模型在三个种子上的跨日期 Macro-F1 均未超过基线。此次试验支持对两个模块的实现和行为进行描述，未验证联合使用它们能提高跨日期识别。")
    relative = Path(os.path.relpath(out, log_path.parent)).as_posix()
    checks = [json.loads(path.read_text()) for path in sorted((root / "verification").glob("full_*.json"))]
    if checks:
        paragraphs += ["### 已训练模型的逐样本复核"]
        for device in sorted({check["device"] for check in checks}):
            group = [check for check in checks if check["device"] == device]
            paragraphs.append(f"{device.upper()} 已核对 {len(group)} 个完整模型、{sum(c['samples'] for c in group)} 次留出样本预测。"
                              f"不同批次及排列下类别一致，网络和最终概率的最大绝对差分别为 "
                              f"{max(c['max_deep_error'] for c in group):.3g} 和 {max(c['max_deployed_error'] for c in group):.3g}。")
    paragraphs += [f"![首个留出日期中每类清单首个样本的局部谱形分解]({relative}/spectral_decomposition.png)",
                   f"![种子 42 的 309 个外层预测，按采集日期着色]({relative}/gate_reliability.png)"]
    paragraphs.append(f"[完整模型混淆矩阵（种子 42）]({relative}/confusion_full.png) · "
                      f"[逐种子指标]({relative}/scores_by_seed.csv) · [逐日期指标]({relative}/scores_by_date.csv) · "
                      f"[所有种子的混淆计数]({relative}/confusion_by_seed.csv) · "
                      f"[日期内相关系数]({relative}/gate_correlations_by_date.csv) · [环境版本]({relative}/environment.json)")
    previous = log_path.read_text(encoding="utf-8")
    before, after = previous.split(BEGIN, 1)
    _, tail = after.split(END, 1)
    here = log_path.with_suffix(".tmp")
    here.write_text(before + BEGIN + "\n\n" + "\n\n".join(paragraphs) + "\n\n" + END + tail, encoding="utf-8")
    here.replace(log_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="outputs/standard_innovations")
    parser.add_argument("--log", help="update the dedicated results section in the experiment log")
    args = parser.parse_args()
    torch.set_num_threads(2)
    report(resolve_path(args.root), resolve_path(args.log) if args.log else None)
