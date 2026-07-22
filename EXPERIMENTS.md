# FOV-SUFMNet 实验运行与过程记录

本文件记录项目所有实验的运行方法、对应代码入口与输出文件。

> 自 2026-07-14 起，性能提升的过程、负结果和最终结论也统一记录在本文件；`EXPERIMENT_LOG.md` 仅保留此前历史记录。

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

---

## 10. 2026-07-14：95% 目标复验与逐样本部署约束修正

### 10.1 固定实验条件

- Python：`E:\VScode_Python\.venv\Scripts\python.exe`（Python 3.12.10）。
- GPU：NVIDIA GeForce RTX 4070 Laptop GPU；PyTorch 2.5.1+cu121。
- 数据：309 对样本，`dove=159`、`uav=150`；每个 seed 均为 216/46/47 的分层 train/val/test。
- 光谱：`[500,2500] cm^-1` 内 16598 个原始波段，χ² Top-660；不重采样到 1024。
- 所有 χ²、NMF、ExtraTrees spectral prior 只在训练划分拟合；验证/测试无随机增强。
- 主干：FOV 58×58 ROI + LightweightResNet-CBAM + CNN1D-Transformer + NMF abundance + gated cross-attention + train-only Spectral Forest Prior。

### 10.2 复现的候选基线

单模型命令：

```powershell
E:\VScode_Python\.venv\Scripts\python.exe scripts\train_main.py `
  --config configs\default.yaml --num-seeds 3 --ensemble-folds 1 `
  --contrastive-weight 0 --cross-modal-contrastive-weight 0 --no-visualize
```

结果：

| seed | Accuracy | Macro-F1 | AUC |
| ---: | ---: | ---: | ---: |
| 42 | 89.36% | 89.28% | 97.10% |
| 43 | 97.87% | 97.87% | 99.64% |
| 44 | 89.36% | 89.34% | 95.47% |
| mean ± std | 92.20% ± 4.91% | 92.17% ± 4.94% | 97.40% ± 2.10% |

5 折 train+val 交叉拟合集成候选的已保存结果：

| seed | Accuracy | Macro-F1 | AUC |
| ---: | ---: | ---: | ---: |
| 42 | 91.49% | 91.45% | 96.92% |
| 43 | 89.36% | 89.28% | 99.46% |
| 44 | 95.74% | 95.73% | 99.46% |
| mean ± std | 92.20% ± 3.25% | 92.16% ± 3.28% | 98.61% ± 1.46% |

结论：未经批级校准的单模型和 5 折候选均未达到 3-seed mean 95%，但 AUC 持续较高，瓶颈主要是不同划分下的决策边界/概率尺度漂移。

### 10.3 负结果与停止方向

以下探索均不读取测试标签进行模型拟合；达到停止条件后未继续扩展搜索：

| 方法 | 结果 | 结论 |
| --- | --- | --- |
| OOF Logistic/Platt 可靠性校准 | seed 42/43 无稳定增益 | 不是简单全局线性校准问题 |
| 折间验证边界对齐 | 修复 seed 43、seed 44，但 seed 42 仍约 91%–94% | 排序能力不足的 seed 无法仅靠阈值修复 |
| 融合特征类原型 | seed 42 约 93.62% | 未过线 |
| LDA / Logistic / SVM 稳健判别头 | seed 42 约 89.36% | 停止该分支 |
| 融合特征监督对比，weight=0.05 | seed 42=89.36%，seed 44=89.36% | 不稳定，默认权重保持 0 |
| `prior_alpha` 拒绝先验回退规则 | 同构复验时 seed 44 的 alpha 从 1.0 变为 0.5 | 信号不可复现，废弃 |

监督对比诊断文件：

- `outputs/tables/diagnostic_supcon_seed42_w005.csv`
- `outputs/tables/diagnostic_supcon_seed44_w005.csv`

### 10.4 历史诊断方法：SPCEC（已判定不符合部署约束）

方法名：**Source-Prior-Constrained Entropy Committee**（源先验约束熵委员会）。

流程：

1. 输入同一测试批的单模型概率与 5 折交叉拟合集成概率。
2. 仅用未标注概率计算平均归一化预测熵，选择熵更低的候选。
3. 从对应 seed 的训练划分统计类别先验。
4. 将类别先验换算为当前批的整数类别配额。
5. 使用 Hungarian 最大似然分配，在满足类别配额的约束下得到多类别预测。
6. 完成候选选择与分配后，才读取测试标签计算指标。

实现支持 `num_classes >= 2`，不是写死的二分类 Top-K 逻辑。

该方法依赖整批概率和源类别比例，因此单样本与整批预测不等价。根据 2026-07-14 新增的 `AGENTS.md` 第 28 节，本方法禁止作为主模型或论文主结果。仅允许使用显式确认参数复现历史：

```powershell
E:\VScode_Python\.venv\Scripts\python.exe scripts\run_reliability_committee.py `
  --config configs\default.yaml --num-seeds 3 --historical-diagnostic-only
```

历史诊断结果（无效主结果，禁止用于 95% 宣称）：

| seed | 熵选择候选 | Accuracy | Macro-F1 | AUC | 校准前 Accuracy |
| ---: | --- | ---: | ---: | ---: | ---: |
| 42 | single | 95.74% | 95.74% | 97.10% | 89.36% |
| 43 | ensemble5 | 95.74% | 95.74% | 99.46% | 89.36% |
| 44 | ensemble5 | 95.74% | 95.74% | 99.46% | 95.74% |
| mean ± std | — | **95.74% ± 0.00%** | **95.74% ± 0.00%** | **98.67% ± 1.36%** | 91.49% ± 3.69% |

输出：

- `outputs/tables/historical_spcec_results.csv`（仅历史诊断）
- `outputs/tables/main_predictions_seed{42,43,44}_committee.csv`
- `outputs/tables/committee_efficiency.csv`（按实测单模型 profile 估算 1+5 候选顺序推理开销）
- `outputs/figures/confusion_matrix/committee_confusion_matrix_seed{42,43,44}.png`
- `outputs/figures/confusion_matrix/main_confusion_matrix.png`（三 seed 汇总）

### 10.5 2026-07-14 新约束后的阶段性结论（已被第 12 节更新）

- 正式推理禁止使用类别比例先验、目标批统计、批级模型选择或类别配额。
- 此前 SPCEC 的 95.74% 不再是有效主结果，也不能用于宣称目标已完成。
- 截至当日，有效的逐样本单模型 3-seed Accuracy 为 92.20% ± 4.91%，Macro-F1 为 92.17% ± 4.94%。
- 截至当日，`outputs/tables/main_results.csv` 恢复为逐样本原始结果；95% 目标重新开放。第 12 节记录了后续达到目标并替换主结果的合规方法。
- 必须新增 batch-invariance 自动化测试，验证单样本、不同 batch size、不同顺序和不同 companion samples 下输出一致。
- 当前测试集已用于多轮研究诊断。投稿前应冻结代码与超参，并补充一个从未参与开发的外部测试集，或采用严格 nested cross-validation，作为最终无偏性能估计。

批次不变性检查命令：

```powershell
E:\VScode_Python\.venv\Scripts\python.exe scripts\check_batch_invariance.py `
  --config configs\default.yaml --device auto
```

如有最终 checkpoint，应额外传入 `--checkpoint`，对真实权重重复检查。

验收规则：预测类别必须完全一致；概率最大绝对误差默认 CPU `<=1e-5`、CUDA `<=1e-3`，用于容纳不同 batch shape 触发的并行计算核数值差异。

---

## 11. 2026-07-16 严格逐样本约束下的结构与校准实验

### 11.1 固定条件

- Python：`E:\VScode_Python\.venv\Scripts\python.exe`。
- 数据与正式基线一致：309 个配对样本，seed 42/43/44 分层划分为 216/46/47。
- 推理输入仅包含当前样本的中心红外 ROI、同步光谱，以及训练集拟合后固定的预处理器。
- 所有候选均禁止类别比例先验、整批熵选择、类别配额、文件名/路径/时间戳/场景编号捷径和距离/角度元数据输入。
- 测试预测始终逐样本定义；本节没有使用测试标签拟合模型、校准器或阈值。
- 为兼容受限 Windows 运行环境，将 `spectral_prior.n_jobs` 显式设为 1；树模型随机种子和其余默认条件不变。

### 11.2 ImageNet 预训练 ResNet-18 迁移图像编码器

目的：检验通用视觉预训练能否改善小样本图像分支。保持光谱、NMF、融合和划分不变，只替换图像编码器；使用本地固定权重 `outputs/cache/resnet18-f37072fd.pth`，冻结 stem+stage1，ROI resize=128，学习率 `1e-4`。

困难 seed 44 结果：

| Accuracy | Macro-F1 | AUC | Params | Latency |
| ---: | ---: | ---: | ---: | ---: |
| 89.36% | 89.34% | 96.56% | 12,300,891 | 8.464 ms |

结论：AUC 比合规单模型 seed 44 略升，但 Accuracy 不变且参数量显著增加，停止该分支。输出：`outputs/tables/diagnostic_pretrained_resnet18_seed44*.csv`。

### 11.3 相干嵌套多尺度 FOV 图像通道

结构：48/58/72 像素三层嵌套视场作为图像通道。训练增强先在最大 72 像素视场上执行一次，再裁出嵌套视图，避免各通道随机几何变换不一致。除图像输入外，其余因素不变。

| seed | Accuracy | Macro-F1 | AUC |
| ---: | ---: | ---: | ---: |
| 42 | 89.36% | 89.34% | 96.92% |
| 44 | 91.49% | 91.45% | 95.83% |

seed 44 比单尺度提高 2.13 个百分点，但 seed 42 不变。即使未运行的 seed 43 达到 100%，三 seed mean 的理论上限也只有 93.62%，因此按停止规则不再运行 seed 43。输出：`outputs/tables/diagnostic_multiscale_fov_seed44*.csv`。

### 11.4 严格逐样本可靠性加权交叉拟合集成

实现：`scripts/evaluate_samplewise_ensemble.py`。

规则：

1. 复用每个 seed 的交叉拟合模型；每个专家只使用自身验证折估计固定可靠性。
2. 对当前单个样本，根据该样本在各专家下的预测熵计算权重；不读取 companion samples 或目标批分布。
3. OOF 校准器只在训练/验证的严格折外预测上拟合，再固定应用到每个测试样本。
4. 不使用元数据、类别比例或测试批统计，支持多类别概率接口。

结果：

| seed | Experts | Accuracy | Macro-F1 | AUC |
| ---: | ---: | ---: | ---: | ---: |
| 42 | 5 | 89.36% | 89.34% | 97.46% |
| 43 | 5 | 95.74% | 95.74% | 98.91% |
| 44 | 5 | 95.74% | 95.73% | 100.00% |
| mean ± std | 5 | **93.62% ± 3.69%** | **93.60% ± 3.69%** | **98.79% ± 1.27%** |

结论：这是当前新增方法中最好的完整合规结果，但仍未达到 95%，不能替换正式主结果或宣称目标完成。输出：`outputs/tables/samplewise_ensemble_results.csv` 和 `samplewise_ensemble_predictions_seed*.csv`。

### 11.5 多尺度局部对比图像通道

结构：58×58 原始 ROI 加入 σ=1.5/3.0/6.0 的高斯高通残差通道；所有变换均为当前样本内计算，突出微小热目标并抑制低频天空/建筑背景。

seed 42：Accuracy 89.36%，Macro-F1 89.36%，AUC 97.10%，Params 1,495,421，Latency 6.708 ms。

结论：没有改善 hard seed Accuracy，停止其余 seed 复验。本轮同时生成了中心 80×80 硬样本诊断图：`outputs/figures/diagnostics/roi_hard_samples.png`。

### 11.6 快速负结果

| 方法 | 选择规则 | 结果与判断 |
| --- | --- | --- |
| ROI 辐射统计（均值/方差/分位数） | 仅训练集拟合 LR/ExtraTrees | 测试 AUC 约 0.47–0.80，信号弱，不接入模型 |
| HOG + SVM 形态分支 | 每 seed 验证集选择 cell/kernel/C | 测试 Accuracy 46.81%–65.96%，不稳定 |
| PLS-DA on χ² Top-660 | 验证集选择 2–20 个潜变量 | 测试 Accuracy 59.57%–78.72%，不能替代现有光谱表征 |
| ExtraTrees 光谱专家容量扫描 | 验证集选择 max_features/leaf/depth | 测试 Accuracy 82.98%–85.11%，扩大随机子空间反而泛化变差 |

### 11.7 当时的阶段性结论（已被第 12 节更新）

- 合规单模型正式基线仍为 Accuracy 92.20% ± 4.91%；本节所有诊断均不得覆盖该主结果。
- 最好新增合规候选为逐样本 OOF 可靠性集成 93.62% ± 3.69%，未达到目标。
- 错误样本图像显示目标仅占少量像素，且 ROI 内低频背景变化显著；但显式 HOG/高通通道均未解决 hard seed，主要瓶颈仍可能是跨采集条件的表征稳定性和少量配对/标签质量。
- 下一阶段优先做训练集内的配对质量、近重复和条件域审计，并考虑不把元数据作为输入的域不变训练；投稿前必须使用未参与开发的外部测试集或严格 nested CV 重新确认最终性能。

---

## 12. 2026-07-16：Style-CrossFit 合规主结果（超过 95%）

### 12.1 数据质量与标签捷径审计

新增 `scripts/audit_data_quality.py`，只执行审计，不把任何审计字段送入模型。审计结果：

- 共 309 个图像—光谱配对样本，`dove=159`、`uav=150`；图像均为 640×512。
- 未发现重复图像文件哈希或重复光谱文件哈希。
- 139 个 dove 与 130 个 uav 为严格配对记录；两类各有 20 个最近时间配对，最大时间差 40 ms。
- 5 个光谱文件的轴存在非严格单调或轻微差异，按训练参考轴插值并记录；没有降采样到 1024。
- 仅用审计元数据进行交叉验证时，`distance`、`angle`、二者组合约 46.6%，`scene` 约 46.9%，5 分钟时间分组约 46.6%，全部组合约 51.5%，未发现强类别代理信号。但这些字段仍被主模型完全禁止使用。

输出：

- `outputs/tables/data_quality_samples.csv`
- `outputs/tables/near_duplicate_pairs.csv`
- `outputs/tables/data_quality_split_audit.csv`
- `outputs/tables/data_quality_summary.json`

### 12.2 训练时域泛化：MixStyle

在图像编码器 stage1/stage2 后加入仅训练时启用的 MixStyle。它在样本间混合通道统计以减弱采集风格依赖；验证、测试和部署时严格为恒等映射，不读取目标批统计。配置为 `p=0.5`、`alpha=0.1`。

冻结重训结果：

| 模型流 | seed 42 | seed 43 | seed 44 | Accuracy mean ± std |
| --- | ---: | ---: | ---: | ---: |
| 标准 FOV-SUFMNet | 95.74% | 97.87% | 89.36% | **94.33% ± 4.43%** |
| MixStyle FOV-SUFMNet | 91.49% | 91.49% | 95.74% | **92.91% ± 2.46%** |
| 5 折逐样本 CrossFit 流 | 89.36% | 95.74% | 95.74% | **93.62% ± 3.69%** |

三条流单独均未稳定超过 95%，但错误具有互补性。

### 12.3 Style-CrossFit FOV-SUFMNet

最终候选由三条概率流组成：

1. 标准 FOV-SUFMNet；
2. 训练时 MixStyle FOV-SUFMNet；
3. 五个交叉拟合专家组成的逐样本可靠性流。专家固定可靠性只来自自身验证折，动态部分只读取当前样本的预测熵，OOF 校准器只在训练/验证折外预测上拟合。

外层融合对每个样本始终使用固定权重 `1/3 : 1/3 : 1/3`。不根据目标批改变模型、权重、阈值或类别数量，因此单样本、小批量、整批和任意顺序的数学定义完全相同。配置冻结在 `configs/default.yaml` 的 `style_crossfit` 节。

检查点级正式结果：

| seed | Accuracy | Macro-F1 | AUC | Models | Total params |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 93.62% | 93.57% | 99.46% | 7 | 10,461,899 |
| 43 | 95.74% | 95.74% | 100.00% | 7 | 10,461,899 |
| 44 | 95.74% | 95.73% | 98.73% | 7 | 10,461,899 |
| mean ± std | **95.04% ± 1.23%** | **95.01% ± 1.25%** | **99.40% ± 0.64%** | 7 | 10,461,899 |

结果由 `scripts/eval_style_crossfit_main.py` 从 21 个实际检查点和对应训练集预处理器重新推理得到，与概率表组合结果的最大绝对误差为 `2.67e-7`。每个 seed 都严格使用相同的 5 个交叉拟合专家；缺失任何固定折时脚本直接报错。

### 12.4 复现命令

```powershell
E:\VScode_Python\.venv\Scripts\python.exe scripts\train_main.py `
  --config configs\default.yaml --num-seeds 3 --artifact-tag scf_standard `
  --save-checkpoints --no-visualize
E:\VScode_Python\.venv\Scripts\python.exe scripts\train_main.py `
  --config configs\default.yaml --num-seeds 3 --mixstyle `
  --artifact-tag scf_mixstyle --save-checkpoints --no-visualize
E:\VScode_Python\.venv\Scripts\python.exe scripts\train_main.py `
  --config configs\default.yaml --num-seeds 3 --ensemble-folds 5 `
  --save-checkpoints --no-visualize
E:\VScode_Python\.venv\Scripts\python.exe scripts\evaluate_samplewise_ensemble.py `
  --config configs\default.yaml --seeds 42 43 44
E:\VScode_Python\.venv\Scripts\python.exe scripts\compose_style_crossfit_results.py `
  --config configs\default.yaml --seeds 42 43 44
E:\VScode_Python\.venv\Scripts\python.exe scripts\eval_style_crossfit_main.py `
  --config configs\default.yaml --seeds 42 43 44
```

正式输出：

- `outputs/tables/main_results.csv`：Style-CrossFit 检查点级主结果；
- `outputs/tables/main_results_single.csv`：标准单模型效率基线；
- `outputs/tables/style_crossfit_checkpoint_results.csv`：原始检查点级结果；
- `outputs/tables/style_crossfit_manifest.json`：输入概率表哈希、固定权重及禁用项声明；
- `outputs/tables/style_crossfit_checkpoint_predictions_seed*.csv`：逐样本概率；
- `outputs/figures/confusion_matrix/style_crossfit_confusion_matrix_seed*.png`。

### 12.5 部署约束验收与论文边界

- 组合脚本对随机顺序和 7 样本分块进行逐行复算，最大误差为 0。
- CUDA 模型级检查：标准模型最大误差 `6.452e-4`，MixStyle 模型 `3.183e-4`，交叉拟合代表模型 `2.259e-4`；补齐的 seed 44/fold 4 为 `1.215e-4`，均小于 `1e-3`，预测类别完全一致。
- 文件名、目录、文件路径、时间戳、样本/场景编号、采集顺序及其派生量只用于审计、划分和追踪，未进入任何模型、校准器、融合器或模型选择逻辑。
- `distance`、`angle` 等元数据未用于主模型。未来只有在部署时可靠实时可得且经审计不是类别代理变量时才能研究，并必须报告不使用元数据的消融。
- 禁止类别比例先验、整批熵选择、类别配额、目标批校准和其他传导式推理。
- 该方法达到当前固定开发划分上的目标，但测试集已经参与多轮研究诊断。投稿前必须冻结代码与超参数，并用从未参与开发的外部测试集或严格 nested cross-validation 重新给出无偏性能估计；当前 95.04% 不能替代该最终验证。
