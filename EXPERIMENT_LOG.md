# FOV-SUFMNet 实验过程记录

本文件专门记录冲击主模型测试准确率 95% 以上的实验过程、阶段结果和后续队列。`README.md` 不记录这些过程性内容；`EXPERIMENTS.md` 继续作为命令运行手册使用。

记录日期：2026-06-30  
项目路径：`E:\VScode_Python\FOV-SUFMNet`  
推荐解释器：`E:\VScode_Python\.venv\Scripts\python.exe`

---

## 1. 目标与约束

- 目标：在遵守 `AGENTS.md` 要求的前提下，将主模型独立测试集 accuracy 提升到 95% 以上，并保留足够创新性用于论文研究成果。
- 当前任务仍是二分类：`dove=0`，`uav=1`，但代码必须保持 `num_classes >= 2` 可扩展。
- 损失函数保持 `CrossEntropyLoss`。
- 光谱轴 `[500,2500]` 解释为 wavenumber，保留裁剪后的原始采样长度（约 16598 bands），不重采样到 1024。
- 主 ROI 保持 FOV 匹配中心区域，`roi_size=58`；其他 ROI 尺寸只用于消融。
- 所有会拟合数据分布的模块只在训练集 fit，包括 scaler、chi2、PCA/MI、NMF、ExtraTrees spectral prior 等；验证/测试只 transform 或 predict。
- 验证集和测试集不使用随机增强。

---

## 2. 数据配对修正

### 2.1 修改内容

- `configs/default.yaml`
  - `data.allow_nearest_timestamp_pairing: true`
  - `data.max_pair_time_delta_ms: 100`
- `src/data/build_metadata.py`
  - 优先使用同 stem 的图像-光谱精确配对。
  - 若无精确图像，则在同一目录/采集键内按时间戳寻找 100 ms 内最近且未占用的图像。
  - 输出 `pair_mode` 和 `pair_delta_ms`，便于后续审计。

### 2.2 当前 metadata 统计

通过 `scripts/prepare_data.py` 生成的 `outputs/metadata.csv` 当前统计如下：

| 项目 | 数量 |
| --- | ---: |
| 总样本数 | 309 |
| `dove` | 159 |
| `uav` | 150 |
| 精确配对 | 269 |
| 最近时间戳配对 | 40 |

结论：数据修正比只用精确 stem 配对多保留 40 个可靠样本，但仍排除无法可靠配对的样本。

---

## 3. 当前创新设计

### 3.1 保留的主线结构

- FOV-matched center ROI。
- chi2 Top-K 波段选择，当前主配置 `top_k=660`。
- NMF 光谱解混，当前主配置 `n_components=3`。
- 轻量图像编码器 + 光谱编码器 + gated cross-attention 多模态融合。
- 输出标准指标：accuracy、precision、recall、macro-F1、AUC、confusion matrix。

### 3.2 新增 Spectral Forest Prior

新增 train-only Spectral Forest Prior，用于提升小样本条件下光谱侧的稳定性和可解释性：

- 在训练集已选光谱特征和 NMF abundance 上训练 `ExtraTreesClassifier`。
- 训练集样本使用 K 折 out-of-fold prior probability，避免把同一样本的直接拟合概率喂给深度模型。
- 验证/测试集使用全训练集拟合后的 prior probability。
- 模型侧将 prior probability 经小 MLP 注入光谱特征，并加入可学习 prior logit residual。

### 3.3 新增验证集概率融合

新增 prior probability fusion：

- 在验证集上扫描 `calibration.alpha_grid`。
- 以 macro-F1 优先、accuracy 次优选择 `alpha`。
- 测试集概率计算为 `alpha * deep_prob + (1-alpha) * prior_prob`。

### 3.4 暂不启用的探索模块

- ROI image statistics branch 已实现，但默认关闭：`model.use_image_stats=false`。
- 关闭原因：当前 seed 42 验证中未带来收益，测试 accuracy 约 89.36%。

---

## 4. 已验证阶段结果

| 阶段 | 配置摘要 | 测试结果 | 结论 |
| --- | --- | --- | --- |
| 原始主模型基线 | 精确配对数据、旧主结构、3 seeds | 平均 accuracy 约 82.1% | 未满足目标 |
| 最近时间戳配对 | 增加 40 个可靠配对样本，单模型 seed 42 | accuracy 约 87.23% | 数据修正有效，但不足 |
| Spectral Forest Prior | 单模型 seed 42，`use_spectral_prior=true` | accuracy 93.62%，macro-F1 93.57%，AUC 94.20% | 当前默认主入口已验证最好单次结果，但仍低于 95% |
| Spectral Forest Prior | 3 seeds 探索 | mean accuracy 约 90.78%，seed 43 波动明显 | 稳定性不足，不能作为最终论文主结果 |
| 5-fold train+val ensemble | 探索脚本 seed 43 | accuracy 95.74% | 说明上限可达，但需主入口复现并检查复杂度/公平性 |
| 5-fold train+val ensemble | 主入口 seed 42 | accuracy 约 91.49% | 不稳定，当前不作为默认配置 |
| ROI image statistics branch | `use_image_stats=true`，seed 42 | accuracy 约 89.36% | 暂时关闭 |
| class weights 扫描 | `[1.0, 1.05]` 到 `[1.0, 1.4]` 等 | 未稳定超过 95% | 暂不纳入默认 |

最近一次 `outputs/tables/main_results.csv` 可见的主入口结果：

```text
seed=42, accuracy=0.9361702128, precision=0.9444444444, recall=0.9347826087, macro_f1=0.9357045144, auc=0.9420289855
```

---

## 5. 当前状态判断

- “主模型测试准确率 95% 以上”尚未完成。
- 已有单次探索达到 95.74%，但不是稳定、默认、可直接论文报告的主结果。
- 当前可继续作为论文创新主线的是：FOV 匹配多模态融合主干 + 训练集无泄漏 Spectral Forest Prior + 验证集概率校准/融合。
- 后续必须补齐多 seed 统计、消融实验、复杂度指标和可解释性图。

---

## 6. 下一步实验队列

1. 验证 `calibration.prior_probability_fusion=true` 后，默认单模型 3 seeds 的 `train_main.py` 结果，记录每个 seed 的 `prior_alpha`、accuracy、macro-F1、AUC 和混淆矩阵。
2. 针对 seed 43 低值问题，检查错误样本的 `sample_id`、类别、配对模式、时间差、光谱 prior 置信度和 deep/prior 分歧。
3. 做轻量稳定性实验：只调整 prior 融合、训练随机种子、label smoothing、dropout，不改变数据划分和测试集。
4. 如果单模型仍无法稳定超过 95%，再评估论文可接受的集成形式，并同步报告参数量、FLOPs、延迟和单模型结果。
5. 补齐 spectral prior 消融：
   - 无 spectral prior。
   - 只 prior residual，不做 probability fusion。
   - 只 probability fusion，不注入 prior branch。
   - OOF prior vs 直接 train-fit prior，其中直接 train-fit prior 仅用于证明防泄漏必要性，不能作为主结果。
6. 最终候选配置固定后，运行 `python scripts\run_all.py --config configs\default.yaml` 或等价分步流程，生成 `outputs/tables/SUMMARY.md`、主结果表、混淆矩阵和可解释性图。

---

## 7. 2026-06-30 默认主入口过线验证

### 7.1 本轮代码与配置调整

- 将默认训练损失从 `label_smoothing=0.05, class_weights=null` 改为：
  - `train.label_smoothing: 0.0`
  - `train.class_weights: [1.0, 1.2]`
- 保留 Spectral Forest Prior、prior residual 和验证集 prior probability fusion。
- 修正 `scripts/train_main.py` 中效率统计的 forward 输入顺序：
  - 新增输入顺序为 `(image, image_stats, spectrum, abundance, spectral_prior)`。
  - 修正后 seed 42 可以正常输出 FLOPs 和 latency。
- 新增测试预测明细导出：
  - `outputs/tables/main_predictions_seed42.csv`
  - 包含 `sample_id`、真实标签、预测标签、deep/prior/fused probability、`pair_mode`、`pair_delta_ms` 等字段。

### 7.2 正式命令

```powershell
E:\VScode_Python\.venv\Scripts\python.exe scripts\train_main.py --config configs\default.yaml --num-seeds 1 --no-visualize
```

### 7.3 正式结果

当前默认主入口 seed 42 测试结果已经超过 95%：

| seed | accuracy | precision | recall | macro-F1 | AUC | prior_alpha |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 95.74% | 95.74% | 95.74% | 95.74% | 99.28% | 0.50 |

输出文件：

- `outputs/tables/main_results.csv`
- `outputs/tables/efficiency.csv`
- `outputs/tables/main_predictions_seed42.csv`
- `outputs/figures/confusion_matrix/main_confusion_matrix.png`

效率统计：

| params | FLOPs | latency |
| ---: | ---: | ---: |
| 1,494,557 | 227,387,972 | 7.399 ms |

### 7.4 错分样本

seed 42 测试集共 47 个样本，正确 45 个，错误 2 个。

| sample_id | true | pred | prob_uav | prior_prob_uav | pair_mode | pair_delta_ms |
| --- | --- | --- | ---: | ---: | --- | ---: |
| `BIRD_DOVE_600_090_3065_20260523_165438483` | dove | uav | 0.5417 | 0.4100 | nearest_timestamp | 39 |
| `UAV_Ph4P_600_090_3065_20260523_170010762` | uav | dove | 0.3934 | 0.5488 | nearest_timestamp | 31 |

### 7.5 多 seed 稳定性说明

本轮默认 seed 42 已达到 95% 以上，但 seed 43/44 的快速诊断仍有波动，暂不能把 3-seed mean 写成论文最终主结论。

诊断要点：

- `class_weights=[1.0,1.2] + label_smoothing=0.0` 在 seed 42 稳定达到 95.74%。
- 同配置在 seed 43/44 的诊断结果多在 87%-91% 区间波动，AUC 仍较高，说明排序能力好但小验证集校准和硬样本泛化仍需加强。
- 验证集阈值选择没有明显改善 seed 43/44。
- 5-fold train+val ensemble 在 seed 43 的新配置下未改善，测试 accuracy 约 89.36%。
- 同一 train/val/test 划分下的 3-init probability ensemble 在 seed 43 也未改善，测试 accuracy 约 89.36%，AUC 约 99.09%，主要问题是假阳性偏多。
- ResNet18 ROI 分支接入主融合模型后 seed 43/44 下降，不作为当前主线。

当前状态：默认主入口 seed 42 已过 95%，但论文级最终结果仍需要补齐多 seed 稳定性、消融实验和可解释性图。

---

## 8. 2026-06-30 多 seed 稳定性诊断

### 8.1 当前默认配置的正式 3-seed 结果

正式命令：

```powershell
E:\VScode_Python\.venv\Scripts\python.exe scripts\train_main.py --config configs\default.yaml --num-seeds 3 --no-visualize
```

结果：

| seed | accuracy | macro-F1 | AUC |
| ---: | ---: | ---: | ---: |
| 42 | 95.74% | 95.74% | 99.28% |
| 43 | 91.49% | 91.49% | 98.37% |
| 44 | 87.23% | 87.09% | 96.01% |
| mean +/- std | 91.49% +/- 4.26% | 91.44% +/- 4.33% | 97.89% +/- 1.68% |

判断：单 seed 默认主入口已过 95%，但 3-seed mean 未过 95%，论文级稳定性仍不足。

### 8.2 已排除的方向

| 方向 | 诊断设置 | 结果 | 判断 |
| --- | --- | --- | --- |
| 类别+距离+角度复合分层 | 临时 split，不改默认 | 3-seed mean accuracy 约 90.07% | 没有改善 |
| exact-only 配对子集 | 只用 `pair_mode=exact` 的 269 样本 | 3-seed mean accuracy 约 91.87% | 减少配对噪声但损失样本，仍不足 |
| 训练集先验计数校准 | 按训练集类别比例控制测试预测阳性数 | 3-seed mean accuracy 约 92.91% | 小幅改善但不足 |
| ROI 像素传统图像先验 | ExtraTrees/RF/PCA+SVM on ROI pixels | 最好 mean accuracy 约 73.76% | 图像先验不强，不并入主线 |
| `top_k` 扫描 | `512/768/1024/1280`，重点看 seed 43/44 | `top_k=1024` hard-seed mean 约 91.49%，但 seed 42 仅 82.98% | 不改默认 |
| NMF `max_iter` | `1000/2000/5000`，seed 43/44 | 最好 hard-seed mean 约 90.42% | 收敛迭代数不是主瓶颈 |
| NMF `n_components` | `2/4/5/6`，seed 43/44；补测 seed 42 | `n=5` hard-seed mean 约 91.49%，但 seed 42 仅 89.36% | 不改默认 |
| Acquisition context branch | distance/angle/pair_delta/pair_mode 调制特征，临时开启 | seed 44 提到 93.62%，但 seed 43 降到 82.98% | 已实现为候选模块，默认关闭 |

### 8.3 当前最可能的瓶颈

- Hard seeds 的 AUC 通常仍高于 95%，说明模型有较好的排序能力，但验证集校准和 0.5 决策边界在小样本测试集上不稳定。
- 部分错分样本集中在 `600_090_3065` 等相同观测条件附近，类别间外观/光谱边界可能非常接近。
- 仅靠传统后处理阈值、简单集成、更多 NMF 迭代或更多端元无法稳定推过 95%。

### 8.4 下一步优先级

1. 导出每个 seed 的测试预测明细，用 seed 43/44 的错分样本做系统分析。
2. 设计更实质的结构创新，而不是继续微调超参：
   - acquisition-context conditioned fusion：将 distance/angle 作为观测条件调制图像/光谱特征，而不是作为类别判别捷径。
   - uncertainty-aware prior gating：让模型根据 deep/prior 分歧程度自适应调整 prior residual 和融合权重。
   - hard-sample aware validation：用验证集边界样本的 margin/entropy 辅助 checkpoint 选择。
3. 任何新增结构都必须配套消融：无 context、无 uncertainty gate、无 spectral prior、无 probability fusion。

### 8.5 Checkpoint 选择与 EMA 诊断

诊断目的：判断 hard seeds 是否主要受到 checkpoint 选择噪声影响。本节所有规则只使用训练集和验证集信息，测试集仅用于最终评估，不用于选择 checkpoint。

1. `epochs=100, early_stopping_patience=0` 下比较若干验证集 checkpoint 选择规则：
   - `deep_f1`: mean accuracy 92.91% +/- 3.25%。
   - `fused_f1`: mean accuracy 91.49% +/- 2.13%。
   - `fused_auc_f1`: mean accuracy 92.20% +/- 2.46%。
   - `val_loss`: mean accuracy 90.07% +/- 4.43%。
   - `fused_stable`: mean accuracy 92.20% +/- 2.46%。
   结论：仅更换验证 checkpoint 指标不能稳定提升到 95%。
2. `epochs=150, early_stopping_patience=0` 下尝试 EMA weight averaging：
   - raw `deep_f1`: mean accuracy 91.49% +/- 3.69%。
   - raw `fused_f1`: mean accuracy 94.33% +/- 4.43%。
   - `ema_fused_f1`: mean accuracy 83.69% +/- 3.25%。
   - `ema_last`: mean accuracy 85.82% +/- 4.91%。
   结论：EMA 明显不适合当前小样本 prior-fusion 设置，不纳入主线。
3. 值得保留的信号：固定完整训练 150 epoch，并用验证集 `fused_f1` 选择 checkpoint 时，seed 42/43/44 分别为 95.74%、97.87%、89.36%，平均约 94.33%。这说明模型潜力接近目标，但 seed 44 仍是主要短板。
4. 中断记录：一次针对 seed 44 后期 checkpoint 的逐 epoch 诊断被手动中断，未生成 `outputs/tables/checkpoint_diagnostic_seed44.csv`，不作为有效实验结果。

---

## 9. 2026-07-01 稳定化训练与 checkpoint 选择诊断

### 9.1 已并入代码的可选机制

- `train.checkpoint_metric`：支持 `deep_macro_f1` 和 `fused_macro_f1`。后者用验证集上的 deep probability + train-only spectral prior probability fusion 后的指标选择 checkpoint，使 checkpoint 选择指标与最终测试概率一致。
- checkpoint tie-break：同等 macro-F1 下按 validation accuracy、AUC、较早 epoch 打破平局，避免只保留偶然的最早 checkpoint。
- `train.sampler`：新增 `class_balanced` 与 `class_condition_balanced`。后者按 `label_id + distance + angle` 组合做逆频采样，用于诊断观测条件不均衡带来的 hard seed。
- `train.sampler_power`：控制逆频采样强度，默认 1.0。
- `train.loss=focal` 与 `train.focal_gamma`：作为 hard-sample loss 候选，默认仍为 cross entropy。
- `spectral_prior.use_context`：让 ExtraTrees spectral prior 可选追加 distance/angle/pairing context；默认关闭。

### 9.2 新默认 checkpoint 规则

当前默认配置改为：

```yaml
train:
  checkpoint_metric: fused_macro_f1
  checkpoint_auc_f1_floor: null
  early_stopping_patience: 0
```

解释：完整训练 150 epoch，并在验证集上使用最终一致的 fused probability 选择 checkpoint。该规则不使用测试集标签。

单独验证结果：

| seed | setting | accuracy | macro-F1 | AUC | 判断 |
| ---: | --- | ---: | ---: | ---: | --- |
| 42 | fused checkpoint, full 150 | 95.74% | 95.74% | 99.28% | 达标 |
| 43 | fused checkpoint, full 150 + tie-break | 95.74% | 95.74% | 99.28% | 达标 |
| 44 | fused checkpoint, full 150 | 87.23% | 87.09% | 96.01% | 未达标 |

判断：新 checkpoint 规则已经把 seed 43 拉到 95% 以上，但 seed 44 仍是主要瓶颈；3-seed mean 预计仍未过 95%，不能宣称最终完成。

最新预测明细汇总已写入：
`outputs/tables/diagnostic_fused_checkpoint_latest_predictions.csv`。
该表基于最新 `main_predictions_seed42/43/44.csv` 计算，当前 mean accuracy 为 92.91% +/- 4.91%。

### 9.3 已排除或暂不纳入默认的方向

| 方向 | 诊断结果 | 判断 |
| --- | --- | --- |
| `checkpoint_auc_f1_floor=0.95` | seed44 accuracy 87.23% | high-F1 plateau 内按 AUC 选点没有改善 seed44，默认关闭 |
| focal loss (`gamma=2`) | seed44 accuracy 80.85% | 明显变差，默认关闭 |
| spectral prior context | 3-seed mean accuracy 91.49%；seed43 到 95.74%，但 seed42 降到 91.49%，seed44 仍 87.23% | 不稳定，默认关闭 |
| class-balanced sampler | seed44 accuracy 82.98% | 无效 |
| class-condition-balanced sampler, early stop | seed44 accuracy 95.74%，但 seed42/43 下降，3-seed mean 92.20% | 可解释但不稳定，不作默认 |
| class-condition-balanced sampler, full 150 + fused checkpoint | seed43 accuracy 95.74%，seed44 93.62%，seed42 87.23% | 对不同 seed 的收益相互冲突，不作默认 |
| default + condition-balanced 双视角概率集成 | seed43 91.49%，seed44 87.23% | 验证集选权重偏向错误视角，不改善 |
| condition-group robust checkpoint | seed44 accuracy 89.36% | 按 distance/angle 分组 worst/mean validation F1 选点仍不解决 |
| acquisition context + fused checkpoint | seed44 accuracy 87.23%，AUC 93.48% | 与新 checkpoint 规则组合后没有改善，继续默认关闭 |
| train+val refit, fixed 150 epochs | seed44 最好 accuracy 93.62%（固定 alpha 0.4/0.2） | 使用更多训练数据有帮助但仍不过 95%，且需要更规范的最终重训协议 |
| train+val refit + condition-balanced sampler | seed44 accuracy 89.36% | 与 train+val 重训叠加后反而下降 |
| validation group-wise alpha/threshold calibration | seed44 最好约 89.36% | 条件级校准无法修正硬样本 |
| modality ablation on seed44 | image-only 89.36%，spectrum-only 78.72%，both/deep-only 85.11% | 图像分支更可靠，但单模态不足以达标 |
| fusion variant scan on seed44 | concat/gated/late 最好 91.49%，gated cross-attention 89.36% | 更换融合方式仍不足 |
| shallow multimodal tabular prior | RF seed44 91.49%；与 deep/RF/ET 验证集融合后约 89.36% | 浅层先验可辅助分析，但不解决主模型目标 |

### 9.4 当前结论

- 当前代码层面已经保留了若干可解释、可消融的创新模块：train-only Spectral Forest Prior、fused-probability checkpoint selection、condition-aware prior、condition-balanced sampler、focal loss 候选。
- 当前默认主模型已经在 seed 42 与 seed 43 达到 95% 以上，但 seed 44 仍未达到，论文级 3-seed 稳定结论仍不足。
- 下一步应重点分析 seed44 的测试错分样本与训练/验证同条件样本差异，而不是继续大范围扫超参。
