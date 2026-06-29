# FOV-SUFMNet 实验运行手册

本文件记录项目所有实验的运行方法、对应代码入口与输出文件。

> 统一约定：除特别说明外，**所有命令都在项目根目录 `E:\VScode_Python\FOV-SUFMNet` 下运行**。
> 消融脚本使用 `python -m src.experiments.xxx` 模块方式，必须在根目录执行。
> Python 解释器为项目虚拟环境：`E:\VScode_Python\.venv\Scripts\python.exe`（已激活 venv 时直接用 `python`）。

---

## 一键全跑 + 结果汇总

```powershell
# 依次运行：prepare -> train_main -> baselines -> 全部消融，并把所有结果表汇总成一份 Markdown
python scripts\run_all.py --config configs\default.yaml

# 快速冒烟（单种子，最快跑通整条链路）
python scripts\run_all.py --num-seeds 1

# 额外包含 5 折交叉验证（较耗时）
python scripts\run_all.py --with-cv

# 只重新生成汇总（不重跑实验）
python scripts\run_all.py --summary-only

# 跳过部分步骤
python scripts\run_all.py --skip-baselines --skip-ablations
```

- 代码入口：[scripts/run_all.py](scripts/run_all.py)
- 行为：每个实验作为独立子进程运行，**单步失败不影响其余步骤**；结束后打印每步状态与用时。
- 汇总输出：`outputs/tables/SUMMARY.md`（汇集 main_results / efficiency / baselines / 各消融 / cv / eval 全部结果表）。
- 可选开关：`--num-seeds N`、`--with-cv`、`--save-checkpoints`、`--no-visualize`、`--summary-only`、`--skip-{prepare,train,baselines,ablations}`。

> 下面 §0–§6 为各实验的单独运行方式（一键脚本内部即按此顺序调用）。

---

## 0. 环境与数据准备（只需一次）

```powershell
# 构建 metadata.csv（配对 <stem>.png + <stem>.csv，解析类别/距离/角度/时间戳）
python scripts\prepare_data.py --config configs\default.yaml
```

- 代码入口：[scripts/prepare_data.py](scripts/prepare_data.py) → [src/data/build_metadata.py](src/data/build_metadata.py)
- 输出：`outputs/metadata.csv`
- 数据布局：`data/<dove|ph4p>/<date>/<stem>.png` + `<stem>.csv`，类别映射 `dove→dove(0)`、`ph4p→uav(1)`。

---

## 1. 主模型训练（对比实验主行）

```powershell
# 多种子训练，报告 mean ± std；训练中自动出可解释性图与效率指标
python scripts\train_main.py --config configs\default.yaml

# 快速冒烟（单种子）
python scripts\train_main.py --config configs\default.yaml --num-seeds 1

# 需要保存权重以便单独 eval/visualize 时
python scripts\train_main.py --config configs\default.yaml --save-checkpoints

# 关闭训练中可视化（更快）
python scripts\train_main.py --config configs\default.yaml --no-visualize
```

- 代码入口：[scripts/train_main.py](scripts/train_main.py)（训练循环 [src/train/trainer.py](src/train/trainer.py)）
- 测试使用**验证集 macro-F1 最优权重**（早停只提前结束训练，不改变所选权重）。
- 输出：
  - `outputs/tables/main_results.csv`（每种子 + mean±std）
  - `outputs/tables/efficiency.csv`（params / FLOPs / 推理延迟）
  - `outputs/figures/confusion_matrix/main_confusion_matrix.png`
  - `outputs/figures/{feature_maps,gradcam,band_importance,spectra}/...`（见 §5）

---

## 2. 对比实验：传统 ML + 单模态/多模态 DL baseline

```powershell
python scripts\run_baselines.py --config configs\default.yaml
# 可选：--num-seeds 1
```

- 代码入口：[scripts/run_baselines.py](scripts/run_baselines.py)
  - 传统 ML：[src/models/baselines.py](src/models/baselines.py)
  - 单模态 DL：[src/models/single_modal.py](src/models/single_modal.py)
  - 共享训练/评估：[src/experiments/common.py](src/experiments/common.py)
- 覆盖方法：
  - sklearn：SVM、RF、KNN、PCA+SVM、chi2+SVM、NMF abundance+SVM
  - 单模态 DL：MLP(spectrum)、1D-CNN(spectrum)、Spectral Transformer(spectrum)、LightweightResNet(ROI)、ResNet18(ROI)
  - 多模态融合：Concat、Late、Gated、Gated Cross-Attention
- 输出：`outputs/tables/baselines.csv`（含 `params` 列）

---

## 3. 消融实验（每次只改一个因素）

```powershell
python -m src.experiments.run_ablation_roi       --config configs\default.yaml
python -m src.experiments.run_ablation_band      --config configs\default.yaml
python -m src.experiments.run_ablation_unmixing  --config configs\default.yaml
python -m src.experiments.run_ablation_fusion    --config configs\default.yaml
python -m src.experiments.run_ablation_modality  --config configs\default.yaml
python -m src.experiments.run_ablation_augment   --config configs\default.yaml
# 各脚本均支持 --num-seeds N
```

| 消融 | 代码入口 | 变量 | 输出 |
| --- | --- | --- | --- |
| ROI 尺度 | [run_ablation_roi.py](src/experiments/run_ablation_roi.py) | 48 / 58 / 64 / 72 | `outputs/tables/ablation_roi.csv` |
| 波段选择 | [run_ablation_band.py](src/experiments/run_ablation_band.py) | none/pca/chi2/mutual_info + chi2 的 K 扫描 | `outputs/tables/ablation_band.csv` |
| 光谱解混 | [run_ablation_unmixing.py](src/experiments/run_ablation_unmixing.py) | without / NMF n=2,3,4,5 | `outputs/tables/ablation_unmixing.csv` |
| 融合方式 | [run_ablation_fusion.py](src/experiments/run_ablation_fusion.py) | concat/late/gated/gated_cross_attention | `outputs/tables/ablation_fusion.csv` |
| 模态贡献 | [run_ablation_modality.py](src/experiments/run_ablation_modality.py) | image / spectrum / 融合无解混 / full | `outputs/tables/ablation_modality.csv` |
| 数据增强 | [run_ablation_augment.py](src/experiments/run_ablation_augment.py) | 无 / 仅图像 / 仅光谱 / 都用 | `outputs/tables/ablation_augment.csv` |

---

## 4. 补充实验：5 折分层交叉验证

```powershell
python scripts\run_cv.py --config configs\default.yaml
# 可选：--k-folds 5
```

- 代码入口：[scripts/run_cv.py](scripts/run_cv.py)
- 每折作为 test，其余折再划出验证集用于早停；pipeline 只在训练折上 fit。
- 输出：`outputs/tables/cv_results.csv`（每折 + mean±std）

---

## 5. 可解释性可视化

训练时默认自动生成（见 §1）。也可对已保存的 checkpoint 单独重跑：

```powershell
# 需先用 --save-checkpoints 训练
python scripts\visualize_main.py --config configs\default.yaml ^
    --checkpoint outputs\checkpoints\best_macro_f1.pth
```

- 代码入口：[scripts/visualize_main.py](scripts/visualize_main.py) → [src/interpret/visualize.py](src/interpret/visualize.py)
- 输出（`outputs/figures/` 下，每类少量样本）：
  - `feature_maps/`：stage2/stage3 多通道激活
  - `gradcam/`：Grad-CAM / Grad-CAM++ 叠加图
  - `band_importance/`：χ² 波段重要性（`selected_bands_*`）、可学习 band attention 权重（`band_attention_*`）
  - `spectra/`：NMF 端元曲线、单样本丰度柱状图

---

## 6. 单独评估已保存模型

```powershell
python scripts\eval_main.py --config configs\default.yaml ^
    --checkpoint outputs\checkpoints\best_macro_f1.pth
```

- 代码入口：[scripts/eval_main.py](scripts/eval_main.py)
- 依赖 `--save-checkpoints` 训练时保存的 checkpoint + pipeline + test 划分。
- 输出：`outputs/tables/eval_main.csv` + 混淆矩阵图。

---

## 7. 常用配置开关（[configs/default.yaml](configs/default.yaml)）

| 配置项 | 作用 | 默认 |
| --- | --- | --- |
| `project.seed` | 基础随机种子 | 42 |
| `split.num_seeds` | 主实验/对比/消融的重复种子数 | 3 |
| `split.k_folds` | 交叉验证折数 | 5 |
| `band_selection.method` / `top_k` | 波段选择方法 / Top-K | chi2 / 660 |
| `unmixing.enabled` / `n_components` | 是否解混 / 端元数 | true / 3 |
| `model.fusion` | 主模型融合方式 | gated_cross_attention |
| `image.roi_size` | 主 ROI 尺寸 | 58 |
| `output.save_checkpoints` | 是否落盘权重/pipeline/划分 | false |
| `visualization.run_during_train` | 训练中是否出图 | true |

命令行可覆盖：`--num-seeds`、`--k-folds`、`--save-checkpoints`、`--no-visualize`。

---

## 8. 进度显示

每个实验脚本启动时打印总场数，运行中打印当前进度，例如：

```
对比实验总数: 共需 39 场实验
对比实验进度: 第 1/39 场 (已用时 0.0s) | SVM (spectrum) | seed=42
...
```

实现见 [src/utils/progress.py](src/utils/progress.py)。

---

## 9. 注意事项

- 所有需要“拟合”的模块（scaler / χ² / PCA / MI / NMF）只在训练集上 fit，再 transform val/test（防泄漏）。
- 测试集/验证集不使用随机增强。
- 损失统一为 `CrossEntropyLoss`，类别数由 `data.num_classes` 驱动，支持后续扩展到多类别。
- 消融脚本每次只改一个模块，其余保持与主实验一致（相同划分、轮数、增强、指标）。
- 设备自动选择：`project.device: auto` → 有 GPU 用 cuda，否则 cpu。
