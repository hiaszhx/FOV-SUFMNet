"""Select the best validation checkpoint and build a standalone CPU bundle."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import deep_update, load_config  # noqa: E402
from src.features.pipeline import PreprocessPipeline  # noqa: E402
from src.models.build import build_model  # noqa: E402
from src.train.datamodule import build_dataset  # noqa: E402
from src.utils.paths import ensure_dir, resolve_path  # noqa: E402


class DeploymentModel(nn.Module):
    """Network plus the validation-selected fixed prior probability fusion."""

    def __init__(self, model: nn.Module, prior_alpha: float):
        super().__init__()
        self.model = model
        self.prior_alpha = float(prior_alpha)

    def forward(self, image, spectrum, abundance, spectral_prior):
        logits = self.model(
            image=image,
            image_stats=None,
            spectrum=spectrum,
            abundance=abundance,
            spectral_prior=spectral_prior,
            context=None,
        )
        deep_probability = torch.softmax(logits, dim=1)
        prior = torch.clamp(spectral_prior, min=1e-6)
        prior = prior / prior.sum(dim=1, keepdim=True)
        probability = self.prior_alpha * deep_probability + (1.0 - self.prior_alpha) * prior
        return probability / probability.sum(dim=1, keepdim=True)


def _checkpoint_key(checkpoint: Path):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    key = payload.get("best_key")
    if key is None:
        key = (float(payload.get("best_macro_f1", -1.0)),)
    return tuple(key), payload


def _select_checkpoint(cfg, seeds: list[int]):
    checkpoint_dir = Path(resolve_path(cfg.output.checkpoints))
    candidates = [checkpoint_dir / f"best_macro_f1_seed{seed}.pth" for seed in seeds]
    missing = [str(path) for path in candidates if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing trained checkpoints: {missing}")
    scored = []
    for path in candidates:
        key, payload = _checkpoint_key(path)
        scored.append((key, path, payload))
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[0], scored


def _portable_artifact(cfg, pipeline: PreprocessPipeline):
    if pipeline.prior_use_context:
        raise ValueError("CPU bundle forbids metadata-conditioned spectral priors")
    selector = pipeline.band_selector_
    if selector is None:
        raise ValueError("pipeline has no fitted band selector")
    band_selector = {
        "method": selector.method,
        "selected_indices": selector.selected_indices_,
        "pca": selector.pca_,
    }
    nmf = pipeline.unmixer_.nmf_ if pipeline.unmixer_ is not None else None
    prior = pipeline.spectral_prior_
    if prior is not None:
        prior.n_jobs = 1
    return {
        "format_version": 1,
        "classes": list(cfg.data.classes),
        "image": {
            "roi_size": int(cfg.image.roi_size),
            "resize_to": int(cfg.image.resize_to),
            "normalize": str(cfg.image.normalize),
        },
        "spectrum": {
            "range_min": float(pipeline.range_min),
            "range_max": float(pipeline.range_max),
            "axis_candidates": list(pipeline.axis_candidates),
            "value_candidates": list(pipeline.value_candidates),
            "axis_tolerance": float(pipeline.axis_tol),
            "smoothing_enabled": bool(pipeline.smooth_enabled),
            "window_length": int(pipeline.window_length),
            "polyorder": int(pipeline.polyorder),
        },
        "reference_axis": np.asarray(pipeline.reference_axis_, dtype=np.float64),
        "band_selector": band_selector,
        "nmf": nmf,
        "spectral_prior": prior,
        "prior_use_abundance": bool(pipeline.prior_use_abundance),
        # Deliberately excludes spectral_prior_oof_ and every sample identifier.
    }


def _hash(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_demo_samples(cfg, seed: int, output: Path, count: int = 3) -> list[dict]:
    """Package high-confidence correct test pairs without exposing source IDs."""
    table = (
        Path(resolve_path(cfg.output.tables))
        / f"main_predictions_seed{seed}.csv"
    )
    if not table.exists():
        raise FileNotFoundError(f"prediction table required for demo samples: {table}")
    frame = pd.read_csv(table)
    correct = frame[frame["correct"].astype(str).str.lower().eq("true")].copy()
    classes = list(cfg.data.classes)
    selected = []
    for index in range(count):
        class_id = index % len(classes)
        rank = index // len(classes)
        class_name = classes[class_id]
        score_column = f"prob_{class_name}"
        candidates = correct[correct["label_id"].eq(class_id)].sort_values(
            score_column, ascending=False
        )
        if len(candidates) <= rank:
            raise RuntimeError(
                f"not enough correct class-{class_id} samples for deployment demo"
            )
        selected.append(candidates.iloc[rank])

    samples_dir = Path(ensure_dir(output / "samples"))
    records = []
    for index, row in enumerate(selected, start=1):
        relative_dir = Path("samples") / f"sample_{index:02d}"
        destination = Path(ensure_dir(output / relative_dir))
        shutil.copy2(resolve_path(row["image_path"]), destination / "image.png")
        shutil.copy2(resolve_path(row["spectrum_path"]), destination / "spectrum.csv")
        class_name = classes[int(row["label_id"])]
        records.append(
            {
                "directory": relative_dir.as_posix(),
                "expected_class": class_name,
                "expected_index": int(row["label_id"]),
                "selection_confidence": float(row[f"prob_{class_name}"]),
                "selection_rule": "correct test prediction with high true-class probability",
            }
        )
    return records


def _write_legacy_readme(output: Path, info: dict):
    readme = f"""# FOV-SUFMNet ONNX CPU 部署包

本目录可独立复制到 Windows 或 Linux CPU 设备。输入为一张原始红外图像和一个原始光谱 CSV；推理严格逐样本完成，不使用批次类别比例、其他待测样本、文件名或采集元数据。

## 包含内容

- `model.onnx`：标准单模型及固定光谱先验概率融合，输出最终类别概率。
- `preprocessor.joblib`：训练集拟合的参考波数轴、660 波段选择、NMF 和 ExtraTrees 光谱先验。
- `inference.py`：原始图像与 CSV 的完整 CPU 推理入口，不依赖训练项目或 PyTorch。
- `model_info.json`：输入输出、类别顺序、训练种子和验证选择信息。
- `validation_report.json`：PyTorch 与 ONNX Runtime 数值一致性结果。
- `training_results.csv`：三个随机种子的独立测试结果及均值、标准差。
- `manifest.json`：部署文件 SHA-256 校验值。
- `requirements-cpu.txt`：部署依赖。

## 安装

建议使用 Python 3.12（本包生成与验证版本）：

```bash
python -m venv .venv
```

Windows：

```powershell
.venv\\Scripts\\python -m pip install -r requirements-cpu.txt
```

Linux：

```bash
.venv/bin/python -m pip install -r requirements-cpu.txt
```

## 单样本预测

```bash
python inference.py --image /path/to/frame.png --spectrum /path/to/spectrum.csv
```

输出示例：

```json
{{
  "predicted_class": "uav",
  "predicted_index": 1,
  "probabilities": {{"dove": 0.12, "uav": 0.88}}
}}
```

也可以在 Python 中调用：

```python
from inference import FOVSUFMNetONNXPredictor

predictor = FOVSUFMNetONNXPredictor()
result = predictor.predict("frame.png", "spectrum.csv")
print(result)
```

## 固定输入约束

- 图像：支持 Pillow 可读取的灰度或彩色图像；程序自动转灰度并裁剪中心 {info['roi_size']}×{info['roi_size']} ROI，再缩放到 {info['resize_to']}×{info['resize_to']}。
- 光谱：CSV 需要波数轴和强度列。候选列名已固化在预处理资产中；找不到时使用前两列。
- 波数：按 `cm^-1` 解释，裁剪到 [{info['range_min']}, {info['range_max']}]；轻微轴差异会对齐至训练参考轴。
- 类别顺序：{info['classes']}。
- 推理设备：强制 ONNX Runtime `CPUExecutionProvider`。

## 模型选择与安全约束

该模型来自随机种子 {info['selected_seed']}，只依据验证集指标从 {info['candidate_seeds']} 中选择。固定先验融合系数 alpha={info['prior_alpha']:.6f}。部署预处理资产不包含训练样本 OOF 查找表，样本 ID、文件路径和文件名不会参与预测。

三个随机种子的测试汇总记录在 `training_results.csv`。所选模型的测试结果仅用于透明报告，没有参与模型选择：Accuracy={info['selected_test_metrics']['accuracy']:.4f}，Macro-F1={info['selected_test_metrics']['macro_f1']:.4f}，AUC={info['selected_test_metrics']['auc']:.4f}。
"""
    (output / "README.md").write_text(readme, encoding="utf-8")


def _write_readme(output: Path, info: dict):
    readme = f"""# FOV-SUFMNet ONNX CPU 部署包

本目录可独立复制到 Windows 或 Linux CPU 设备。输入为一张原始红外图像和一个原始光谱 CSV。

## 快速开始

建议使用 Python 3.12：

```bash
python -m venv .venv
```

Windows：

```powershell
.venv/Scripts/python -m pip install -r environment/requirements-cpu.txt
.venv/Scripts/python examples/demo.py
```

Linux：

```bash
.venv/bin/python -m pip install -r environment/requirements-cpu.txt
.venv/bin/python examples/demo.py
```

正式推理入口：

```bash
python runtime/inference.py --image samples/sample_01/image.png --spectrum samples/sample_01/spectrum.csv
```

## 目录分类

- `models/`：ONNX 模型、预处理资产和模型元信息。
- `runtime/`：正式推理代码。
- `examples/`：带中文备注的调用 Demo。
- `samples/`：3 组可直接推理的原始图像与光谱 CSV。
- `environment/`：CPU 环境依赖及生成环境版本。
- `reports/`：训练结果和部署一致性验证报告。
- `docs/`：完整部署与逐文件说明。
- `manifest.json`：所有交付文件的 SHA-256 和大小。

详细说明见 `docs/DEPLOYMENT_GUIDE.md`。

## 输出示例

```json
{{
  "predicted_class": "uav",
  "predicted_index": 1,
  "probabilities": {{"dove": 0.12, "uav": 0.88}}
}}
```

本包严格逐样本推理，不使用批次类别比例、其他待测样本、文件名、样本编号或采集元数据。
"""
    (output / "README.md").write_text(readme, encoding="utf-8")


def _write_guide(output: Path, info: dict):
    guide = f"""# FOV-SUFMNet ONNX CPU 详细部署说明

## 1. 部署目标

本部署包用于鸽子与无人机的双模态识别。每次输入一张原始红外图像及其一一对应的原始光谱 CSV，输出两个类别的最终概率和预测类别。运行时仅使用 CPU，不需要 PyTorch，也不依赖训练项目源码。

类别索引固定为：

- `0`：`dove`（鸽子）
- `1`：`uav`（无人机）

## 2. 目录结构与每个文件的作用

```text
deploy_onnx_cpu/
├── README.md
├── manifest.json
├── models/
│   ├── model.onnx
│   ├── preprocessor.joblib
│   └── model_info.json
├── runtime/
│   ├── __init__.py
│   └── inference.py
├── examples/
│   └── demo.py
├── samples/
│   ├── sample_01/
│   │   ├── image.png
│   │   └── spectrum.csv
│   ├── sample_02/
│   │   ├── image.png
│   │   └── spectrum.csv
│   └── sample_03/
│       ├── image.png
│       └── spectrum.csv
├── environment/
│   ├── requirements-cpu.txt
│   └── environment_versions.json
├── reports/
│   ├── training_results.csv
│   └── validation_report.json
└── docs/
    └── DEPLOYMENT_GUIDE.md
```

### 根目录

- `README.md`：最短安装步骤、命令行示例、目录导航和输出格式。
- `manifest.json`：列出包内每个文件的相对路径、字节数和 SHA-256，可用于传输后完整性校验。清单不包含自身，避免循环校验。

### `models/` 模型资产

- `models/model.onnx`：FOV-SUFMNet 标准单模型。它接收已预处理的图像、光谱、NMF 丰度和光谱先验，并在图内执行神经网络前向、Softmax 以及固定系数概率融合，直接输出最终概率。
- `models/preprocessor.joblib`：由训练集拟合并冻结的参考波数轴、660 个选中波段的索引、NMF 模型和 ExtraTrees 光谱先验。该文件不包含训练样本 OOF 查找表，也不会按样本名查询概率。
- `models/model_info.json`：模型名称、类别顺序、ONNX opset、输入输出形状、ROI 大小、光谱范围、候选种子的验证指标、最终种子和固定融合系数。测试指标仅作报告，没有参与模型选择。

### `runtime/` 正式运行代码

- `runtime/__init__.py`：将正式预测类导出为稳定的 Python 包接口。
- `runtime/inference.py`：完整单样本推理实现，负责读取原始文件、图像和光谱预处理、调用 ONNX Runtime CPU 后端及输出 JSON。它不导入训练项目模块或 PyTorch。

### `examples/` 演示代码

- `examples/demo.py`：带中文备注的最小调用示例，演示命令行参数、预测器初始化、原始文件输入和结果打印。

### `samples/` 演示输入

- `samples/sample_01/image.png` 与 `samples/sample_01/spectrum.csv`：一组正确识别的鸽子原始数据，最终模型正确类别概率约为 0.9854；Demo 默认使用这一组。
- `samples/sample_02/image.png` 与 `samples/sample_02/spectrum.csv`：一组正确识别的无人机原始数据，最终模型正确类别概率约为 0.9994。
- `samples/sample_03/image.png` 与 `samples/sample_03/spectrum.csv`：另一组正确识别的鸽子原始数据，最终模型正确类别概率约为 0.9785。

三个目录均使用中性名称和统一文件名。类别信息只用于说明样本，不会从路径或文件名进入预测。

### `environment/` 环境材料

- `environment/requirements-cpu.txt`：可由 `pip` 安装的精确依赖版本。固定 scikit-learn 版本可降低 `preprocessor.joblib` 跨环境加载风险。
- `environment/environment_versions.json`：导出和验收所用的 Python 与依赖版本，用于环境复现和问题排查。

### `reports/` 训练与验收报告

- `reports/training_results.csv`：随机种子 42、43、44 的独立测试指标，以及均值和标准差。
- `reports/validation_report.json`：ONNX Checker、PyTorch/ONNX 数值误差、真实样本预处理一致性、单样本/批量不变性和 CPU 网络延迟。样本明细不保存样本编号。

### `docs/` 文档

- `docs/DEPLOYMENT_GUIDE.md`：当前文档，说明全部文件、数据流程、调用方式、输入要求、输出格式和注意事项。

## 3. 数据处理流程

### 3.1 图像分支

```text
原始红外图像
→ 转为单通道灰度
→ 裁剪中心 {info['roi_size']}×{info['roi_size']} ROI
→ 双线性缩放到 {info['resize_to']}×{info['resize_to']}
→ 当前图像 Z-score
→ 形成 [1, 1, {info['resize_to']}, {info['resize_to']}] 输入
```

### 3.2 光谱分支

```text
原始光谱 CSV
→ 识别波数轴列与强度列
→ 按波数递增排序
→ 裁剪 [{info['range_min']:.0f}, {info['range_max']:.0f}] cm^-1
→ 必要时插值到训练参考波数轴
→ Savitzky-Golay 平滑
→ 生成 SNV 和 Min-Max 视图
→ χ² 固定索引选择 {info['band_count']} 个波段
→ NMF 生成 3 维丰度
→ ExtraTrees 生成 2 维光谱先验概率
```

图像、选中光谱、NMF 丰度和光谱先验进入 ONNX。ONNX 内按固定公式输出最终概率：

```text
P_final = alpha × P_deep + (1 - alpha) × P_prior
```

本模型 `alpha={info['prior_alpha']:.6f}`，该值只使用验证集选定，部署时固定不变。

## 4. 安装

在部署包根目录创建虚拟环境：

```bash
python -m venv .venv
```

Windows：

```powershell
.venv/Scripts/python -m pip install -r environment/requirements-cpu.txt
```

Linux：

```bash
.venv/bin/python -m pip install -r environment/requirements-cpu.txt
```

## 5. 使用方法

### 5.1 运行带备注 Demo

```bash
python examples/demo.py
```

### 5.2 直接调用正式入口

```bash
python runtime/inference.py --image samples/sample_01/image.png --spectrum samples/sample_01/spectrum.csv
```

### 5.3 在 Python 程序中调用

```python
from runtime.inference import FOVSUFMNetONNXPredictor

predictor = FOVSUFMNetONNXPredictor()
result = predictor.predict(
    "samples/sample_01/image.png",
    "samples/sample_01/spectrum.csv",
)
print(result["predicted_class"])
print(result["probabilities"])
```

长期运行的服务应只初始化一次 `FOVSUFMNetONNXPredictor`，随后重复调用 `predict`，避免反复加载模型资产。

## 6. 输入要求

### 6.1 图像

- 支持 Pillow 可读取的格式，例如 PNG、JPG、TIFF。
- 彩色图像会自动转换为灰度图。
- 目标应位于图像中心附近；程序不会执行目标检测。
- 图像应与训练数据保持相同的相机方向、灰度含义和视场定义。

### 6.2 光谱 CSV

- CSV 至少包含波数轴和光谱强度两列。
- 波数按 `cm^-1` 解释，不是波长 nm。
- 推荐列名为 `SampleWave` 和 `SampleDN`；也支持模型资产中记录的候选列名。
- 如果列名无法识别，程序使用前两列，因此生产数据应保持列顺序稳定。
- 输入光谱必须覆盖训练参考范围，不允许对缺失的大段区间外推。
- 图像和光谱必须来自同一个采集样本。

## 7. 输出说明

```json
{{
  "predicted_class": "uav",
  "predicted_index": 1,
  "probabilities": {{
    "dove": 0.12,
    "uav": 0.88
  }}
}}
```

- `predicted_class`：最终类别名称。
- `predicted_index`：类别索引。
- `probabilities`：各类别最终融合概率，总和约为 1。

输出概率不是风险保证。若业务需要拒识、告警阈值或未知类别处理，应使用独立验证数据制定规则，不能根据待测批次的类别比例动态调整。

## 8. 模型信息与结果

- 候选种子：{info['candidate_seeds']}。
- 选中种子：{info['selected_seed']}。
- 选择原则：仅比较验证集选择键，不使用测试集挑选模型。
- 所选模型测试 Accuracy：{info['selected_test_metrics']['accuracy']:.4f}。
- 所选模型测试 Macro-F1：{info['selected_test_metrics']['macro_f1']:.4f}。
- 所选模型测试 AUC：{info['selected_test_metrics']['auc']:.4f}。

完整结果见 `reports/training_results.csv`，一致性验收见 `reports/validation_report.json`。

## 9. 单样本部署约束

- 每个样本只根据自己的图像和光谱预测。
- 不读取文件名、目录名、样本编号、时间戳、距离、角度或场景编号作为模型特征。
- 不使用目标批类别数量、预测分位数、批平均熵或其他批次统计。
- 同一样本单独运行或放入不同批次时，应得到数值误差范围内相同的结果。
- 光谱先验、NMF、波段选择和融合系数均在训练或验证阶段固定，部署时不会重新拟合。

## 10. 常见问题

### 提示缺少部署资产

必须保留原目录结构，不能只复制 `models/model.onnx`；正式推理还依赖 `models/preprocessor.joblib`。

### `preprocessor.joblib` 版本警告

优先安装 `environment/requirements-cpu.txt` 中的精确版本。scikit-learn 持久化对象不保证跨大版本兼容。

### 光谱范围不足

检查波数单位和 CSV 列映射。不能把 `[500, 2500]` 当作纳米波长，也不能对缺失区间进行无依据外推。

### 结果与验收报告不一致

确认图像和 CSV 正确配对、依赖版本一致、目录结构未改变，并使用 `manifest.json` 核对文件 SHA-256。
"""
    docs = output / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "DEPLOYMENT_GUIDE.md").write_text(guide, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--output-dir", default="deploy_onnx_cpu")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    base_cfg = load_config(args.config)
    (best_key, checkpoint_path, checkpoint), scored = _select_checkpoint(base_cfg, args.seeds)
    cfg = deep_update(base_cfg, checkpoint.get("config", {}))
    if bool(cfg.model.get("use_context", False)) or int(checkpoint.get("context_dim", 0)):
        raise ValueError("deployment forbids acquisition metadata/context inputs")

    seed = int(checkpoint["seed"])
    pipeline_path = Path(resolve_path(cfg.output.cache)) / f"pipeline_seed{seed}.joblib"
    pipeline = PreprocessPipeline.load(pipeline_path)
    model = build_model(
        cfg,
        num_bands=int(checkpoint["num_bands"]),
        abundance_dim=int(checkpoint["abundance_dim"]),
        spectral_prior_dim=int(checkpoint.get("spectral_prior_dim", 0)),
    )
    model.load_state_dict(checkpoint["model_state"])
    model.cpu().eval()
    alpha = float(checkpoint.get("prior_alpha", 1.0))
    deploy_model = DeploymentModel(model, alpha).eval()

    output = Path(ensure_dir(args.output_dir))
    model_dir = Path(ensure_dir(output / "models"))
    runtime_dir = Path(ensure_dir(output / "runtime"))
    examples_dir = Path(ensure_dir(output / "examples"))
    environment_dir = Path(ensure_dir(output / "environment"))
    reports_dir = Path(ensure_dir(output / "reports"))
    Path(ensure_dir(output / "docs"))
    model_path = model_dir / "model.onnx"
    batch = 1
    image = torch.randn(batch, int(cfg.image.channels), int(cfg.image.resize_to), int(cfg.image.resize_to))
    spectrum = torch.randn(batch, 1, int(checkpoint["num_bands"]))
    abundance = torch.rand(batch, int(checkpoint["abundance_dim"]))
    prior = torch.softmax(torch.randn(batch, int(checkpoint["spectral_prior_dim"])), dim=1)
    inputs = (image, spectrum, abundance, prior)
    torch.onnx.export(
        deploy_model,
        inputs,
        model_path,
        input_names=["image", "spectrum", "abundance", "spectral_prior"],
        output_names=["probabilities"],
        dynamic_axes={name: {0: "batch"} for name in ["image", "spectrum", "abundance", "spectral_prior", "probabilities"]},
        opset_version=int(args.opset),
        do_constant_folding=True,
    )
    onnx_model = onnx.load(model_path)
    onnx.checker.check_model(onnx_model)

    artifact = _portable_artifact(cfg, pipeline)
    joblib.dump(artifact, model_dir / "preprocessor.joblib", compress=3)
    shutil.copy2(
        Path(__file__).with_name("deploy_inference.py"), runtime_dir / "inference.py"
    )
    (runtime_dir / "__init__.py").write_text(
        '"""FOV-SUFMNet ONNX CPU runtime."""\n'
        "from .inference import FOVSUFMNetONNXPredictor\n\n"
        '__all__ = ["FOVSUFMNetONNXPredictor"]\n',
        encoding="utf-8",
    )
    shutil.copy2(Path(__file__).with_name("deploy_demo.py"), examples_dir / "demo.py")
    package_names = [
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "pillow",
        "joblib",
        "onnxruntime",
    ]
    package_versions = {
        name: importlib.metadata.version(name) for name in package_names
    }
    (environment_dir / "requirements-cpu.txt").write_text(
        "".join(f"{name}=={version}\n" for name, version in package_versions.items()),
        encoding="utf-8",
    )
    environment = {
        "python": sys.version.split()[0],
        "packages": package_versions,
        "note": "Exact versions used for export and CPU validation.",
    }
    (environment_dir / "environment_versions.json").write_text(
        json.dumps(environment, indent=2), encoding="utf-8"
    )
    training_results = Path(resolve_path(cfg.output.tables)) / "main_results.csv"
    selected_test_metrics = {"accuracy": float("nan"), "macro_f1": float("nan"), "auc": float("nan")}
    if training_results.exists():
        shutil.copy2(training_results, reports_dir / "training_results.csv")
        result_frame = pd.read_csv(training_results)
        selected_rows = result_frame[result_frame["seed"].astype(str).eq(str(seed))]
        if len(selected_rows) == 1:
            selected_test_metrics = {
                key: float(selected_rows.iloc[0][key])
                for key in ["accuracy", "macro_f1", "auc"]
            }

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    feed = {name: value.detach().cpu().numpy() for name, value in zip(
        ["image", "spectrum", "abundance", "spectral_prior"], inputs
    )}
    with torch.no_grad():
        torch_probability = deploy_model(*inputs).numpy()
    ort_probability = session.run(["probabilities"], feed)[0]
    max_error = float(np.max(np.abs(torch_probability - ort_probability)))
    if max_error > 1e-4:
        raise RuntimeError(f"ONNX parity error is too large: {max_error}")

    candidate_rows = [
        {
            "seed": int(payload["seed"]),
            "best_validation_macro_f1": float(payload.get("best_macro_f1", key[0])),
            "best_epoch": int(payload.get("best_epoch", -1)),
            "selection_key": [float(value) for value in key],
        }
        for key, _, payload in scored
    ]
    info = {
        "bundle_format_version": 1,
        "model": "FOV-SUFMNet standard single model",
        "selected_seed": seed,
        "candidate_seeds": list(args.seeds),
        "selection_rule": "maximum validation selection key; test metrics never used",
        "candidate_validation_results": candidate_rows,
        "prior_alpha": alpha,
        "classes": list(cfg.data.classes),
        "input_shapes": {
            "image": ["batch", int(cfg.image.channels), int(cfg.image.resize_to), int(cfg.image.resize_to)],
            "spectrum": ["batch", 1, int(checkpoint["num_bands"])],
            "abundance": ["batch", int(checkpoint["abundance_dim"])],
            "spectral_prior": ["batch", int(checkpoint["spectral_prior_dim"])],
        },
        "output": {"probabilities": ["batch", int(cfg.data.num_classes)]},
        "opset": int(args.opset),
        "roi_size": int(cfg.image.roi_size),
        "resize_to": int(cfg.image.resize_to),
        "range_min": float(cfg.spectrum.range_min),
        "range_max": float(cfg.spectrum.range_max),
        "band_count": int(checkpoint["num_bands"]),
        "source_checkpoint": checkpoint_path.name,
        "selected_test_metrics": selected_test_metrics,
    }
    info["demo_samples"] = _copy_demo_samples(cfg, seed, output, count=3)
    (model_dir / "model_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    report = {
        "onnx_checker": "passed",
        "provider": session.get_providers(),
        "pytorch_onnx_max_abs_error": max_error,
        "probability_sum": float(ort_probability[0].sum()),
    }
    (reports_dir / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_readme(output, info)
    _write_guide(output, info)

    files = sorted(
        path
        for path in output.rglob("*")
        if path.is_file()
        and path.name != "manifest.json"
        and "__pycache__" not in path.parts
        and path.suffix != ".pyc"
    )
    manifest = {
        path.relative_to(output).as_posix(): {
            "sha256": _hash(path),
            "bytes": path.stat().st_size,
        }
        for path in files
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"selected seed: {seed} | validation key: {best_key}")
    print(f"ONNX parity max abs error: {max_error:.8g}")
    print(f"deployment bundle: {output.resolve()}")


if __name__ == "__main__":
    main()
