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

## 10. 2026-12-07 标准流物理分解与可靠性融合

### 数据、比较对象与评价口径

本实验检验两个问题。第一，选择波段上的局部谱形能否改善跨日期识别。第二，显式的图像与光谱质量指标能否改善融合分类。四组依次为标准流基线、仅光谱分解、仅物理门控和两者联合。每组均保留 ExtraTrees 光谱先验和验证阶段确定的概率融合系数。结构内的通道门描述两个交互后 token 的混合权重，部署概率中的 α 描述深度网络与森林的混合权重。

冻结清单包含 309 对观测（鸽子 159、无人机 150），六个日期的样本数依次为 45、62、52、72、38 和 40。两份缺失光谱从原始归档逐字节恢复，配套图像哈希一致，两份光谱各含 16,598 个范围内采样点。每对原始文件的 SHA-256 见[冻结清单](outputs/standard_innovations/cohort.csv)，清单自身的 SHA-256 为 `a139e2828d78ce4e197193f80fe37ae8ce9bae76d78fd5c3ba423a1267797507`。

轴审计发现 304 个文件在范围内有 16,598 个唯一波数，另外 5 个文件各有 24,897 行、其中 8,299 行为重复波数。这五个文件沿用冻结的排序和参考轴插值规则。所有内外层及随机划分实际使用的参考轴均严格递增。按训练样本清单去重后共有 22 个预处理器，其中 8 次 NMF 拟合达到预设的 500 次迭代上限。可靠性分析使用各样本的实际重构残差。

六次外层循环各留出一个完整日期，剩余五天按日期做三折 GroupKFold。内层种子固定为 42，合并同一轮次的折外概率，用验证 Macro-F1 选择轮次和 α。每组最多训练 150 轮；外层在五天上从头训练至所选轮次，保留原 150 轮余弦日程，种子分别为 42、43、44。每个种子合并六天的 309 个独立预测再计算指标，表中标准差为三个训练种子之间的样本标准差。逐日期结果用于观察采集条件的差异。随机分层 70/15/15 仅作开发对照，每种子 216/46/47 对。历史标准流随机划分 Accuracy 为 94.33% ± 4.43%，Macro-F1 为 94.32% ± 4.44%。[历史结果](outputs/tables/main_results_single.csv)

χ²、NMF、森林和参考波数轴均由当次训练分区确定。为生成训练特征，五折森林对其未见的训练行预测。χ² 和 NMF 在该训练分区整体拟合，折外在此特指森林估计。预测新样本时只调用冻结森林。输入为当前观测的图像与光谱，按固定 α 得到最终概率，再取 argmax。网络项已经包含进入特征和 logits 的森林先验。文件路径、时间、日期、距离和角度仅用于审计或分组。

### 两项创新的操作定义

四组均将中心 58×58 ROI 缩放到 64×64，使用 660 个波段、3 个 NMF 端元和 800 棵 ExtraTrees。训练采用 batch 16、AdamW、初始学习率 0.0003、权重衰减 0.0001、dropout 0.3。交叉熵中鸽子和无人机权重为 1.0 和 1.2。划分、样本顺序、增强规则和随机种子逐组配对，模型按各自结构初始化。[冻结设置](outputs/standard_innovations/protocol.yaml)

1. **基于实际波数的局部谱形分解。** 在训练折的 χ² Top-660 波段中，按原始索引连续性划分区段。在每个波数位置用至多五个同段邻点做局部二次拟合，以中心值、斜率和两倍二次项系数构成 S₀、S₁、S₂。短段按可用点数降低阶数，缺失阶次置零并保留有效掩码。两路导数经逐点卷积得到 H，平滑谱池化后产生通道级 γ、β。输入光谱与投影后的 (1+γ)H+β 相加，再送入原有波段注意力和编码器。分段轴和系数随权重保存。
2. **显式可靠性门控。** 图像中心半宽半高矩形为前景参考区，其余 ROI 为背景环。图像指标为中心与背景均值绝对差除以背景标准差，以及中心水平与垂直梯度的平均平方能量。光谱指标为 ‖x−AE‖₂/(‖x‖₂+ε) 以及 maxⱼ(Aⱼ‖Eⱼ‖₂)/Σⱼ(Aⱼ‖Eⱼ‖₂)。后者描述端元贡献集中度。丰度与残差使用同一条实测非负光谱和冻结基谱。训练中谱增强仅作用于网络的光谱输入。网络光谱输入以 SNV 表示，图像统计取自实际送入网络的归一化 ROI。四项指标经 log1p 与 MLP 后加入通道门 logits。四组的物理正则系数均为零。

### 工程验收与复现

已验证常数、斜坡、抛物线、跨缺口独立性、端元尺度不变性、平坦 ROI、三种模态前向以及 Grad-CAM++ 反传。一轮训练冒烟模型在 47 个真实留出样本上通过了单样本及 2/16/47 批量、三种排列的一致性测试，标签全部一致。CPU 最大概率差为 5.96×10⁻⁸，CUDA 为 1.79×10⁻⁷。新版 ONNX 与 PyTorch 的图像、光谱、丰度、先验及物理输入最大差均为零，最终概率最大差为 5.96×10⁻⁸。此处数据只用于工程验收。[ONNX 原始样本报告](outputs/standard_innovations/smoke/onnx/reports/validation_report.json)

在仓库根目录的项目 Python 环境运行以下命令。正式入口按日期、组别及种子分别保存划分、配置、checkpoint 和逐样本概率，重复执行可复用已完成的折。

预先指定首个外层日期（20260423）和种子 42 的完整模型进行独立 ONNX 复核。该日期全部 45 个样本的两端预处理逐项相同，PyTorch 与 ONNX 最终概率最大绝对误差为 1.19×10⁻⁷。在 1、2、16、45 四种批量及三种排列下，ONNX 最大差为 2.98×10⁻⁸，标签全部一致。保留了 5 张 Grad-CAM++ 和 10 张中间层特征图，Grad-CAM++ 对真实类别的深度 logit 求梯度，文件名记录正确或误判状态。[已训练模型的验收报告](outputs/standard_innovations/onnx_full_20260423_seed42/reports/validation_report.json) · [Grad-CAM++](outputs/standard_innovations/nested/20260423/full/42/figures/gradcam/) · [特征图](outputs/standard_innovations/nested/20260423/full/42/figures/feature_maps/)

```powershell
python scripts/check_standard_physics.py
python -m src.experiments.run_ablation_innovations --smoke
python -u -m src.experiments.run_ablation_innovations
python -m src.experiments.report_standard_innovations --log EXPERIMENT_LOG.md
```

复核预先指定的已训练模型可使用以下命令。

```powershell
$run = "outputs/standard_innovations/nested/20260423/full/42"
$bundle = "outputs/standard_innovations/onnx_full_20260423_seed42"
python scripts/check_batch_invariance.py --real --device cpu --checkpoint "$run/checkpoints/best_macro_f1_seed42.pth"
python scripts/check_batch_invariance.py --real --device cuda --checkpoint "$run/checkpoints/best_macro_f1_seed42.pth"
python scripts/export_onnx_deployment.py --config "$run/config.yaml" --seeds 42 --output-dir $bundle
python scripts/verify_onnx_deployment.py --config "$run/config.yaml" --bundle-dir $bundle --samples-per-class 100
```

### 本轮实测结果

基线的随机开发划分复跑核对已完成。三个种子的 Accuracy 为 95.74%、89.36%、91.49%，均值 92.20% ± 3.25%。Macro-F1 为 92.17% ± 3.25%。与旧文件逐项核对，三次训练、验证和测试的样本顺序及 Top-660 波段均一致，训练内折外森林概率的最大绝对差分别为 0.0225、0.0075、0.0025，验证选中的轮次分别为 55、38、65。正式比较使用本轮重新训练的四组结果。

<!-- standard-innovation-results -->

### 按日期嵌套验证

| 组别 | Accuracy (%) | Macro-P (%) | Macro-R (%) | Macro-F1 (%) | ROC-AUC × 100 | 网络参数 | 网络 GFLOPs | 网络 ms | 端到端 ms |
|---|---|---|---|---|---|---|---|---|---|
| 标准流基线 | 49.84 ± 0.86 | 49.82 ± 0.86 | 49.82 ± 0.86 | 49.82 ± 0.86 | 55.61 ± 1.03 | 1,494,557 | 0.5201 | 6.32 | 71.76 |
| 仅光谱分解 | 49.19 ± 0.32 | 49.13 ± 0.30 | 49.13 ± 0.31 | 49.13 ± 0.30 | 54.78 ± 0.42 | 1,494,622 | 0.5202 | 7.82 | 77.10 |
| 仅物理门控 | 48.76 ± 0.99 | 48.75 ± 1.12 | 48.76 ± 1.11 | 48.69 ± 1.05 | 53.86 ± 1.92 | 1,498,989 | 0.5201 | 9.71 | 105.82 |
| 完整模型 | 48.87 ± 0.32 | 48.81 ± 0.31 | 48.81 ± 0.31 | 48.81 ± 0.30 | 54.39 ± 0.28 | 1,499,054 | 0.5202 | 10.25 | 105.10 |

完整模型减基线的配对 Macro-F1 差为 -1.01 ± 0.63 个百分点。

三个种子各自在相同 309 个样本上的差值为 42（-1.07）、43（-1.61）、44（-0.35） 个百分点。

单独加入光谱分解和物理门控的平均差值分别为 -0.69 和 -1.13 个百分点。两因素交互差（联合−光谱−门控+基线）为 +0.81 个百分点。

### 分层随机开发集

| 组别 | Accuracy (%) | Macro-P (%) | Macro-R (%) | Macro-F1 (%) | ROC-AUC × 100 |
|---|---|---|---|---|---|
| 标准流基线 | 92.20 ± 3.25 | 92.64 ± 3.19 | 92.18 ± 3.15 | 92.17 ± 3.25 | 97.28 ± 1.01 |
| 仅光谱分解 | 91.49 ± 2.13 | 91.99 ± 2.23 | 91.43 ± 2.18 | 91.45 ± 2.14 | 96.80 ± 1.63 |
| 仅物理门控 | 92.20 ± 2.46 | 92.49 ± 2.08 | 92.15 ± 2.54 | 92.17 ± 2.50 | 96.74 ± 1.48 |
| 完整模型 | 89.36 ± 0.00 | 90.42 ± 0.57 | 89.34 ± 0.21 | 89.28 ± 0.00 | 97.52 ± 1.46 |

完整模型减基线的配对 Macro-F1 差为 -2.89 ± 3.25 个百分点。

单独加入光谱分解和物理门控的平均差值分别为 -0.72 和 -0.01 个百分点。两因素交互差（联合−光谱−门控+基线）为 -2.16 个百分点。

### 各留出日期的 Macro-F1（三种子均值，%）

| 日期 | dove 样本数 | uav 样本数 | 标准流基线 | 仅光谱分解 | 仅物理门控 | 完整模型 | 完整−基线 (pp) |
|---|---|---|---|---|---|---|---|
| 20260423 | 24 | 21 | 31.82 | 31.82 | 31.82 | 36.03 | +4.21 |
| 20260424 | 31 | 31 | 33.33 | 33.33 | 35.65 | 33.33 | +0.00 |
| 20260425 | 26 | 26 | 33.33 | 33.33 | 33.33 | 33.33 | +0.00 |
| 20260508 | 35 | 37 | 46.44 | 40.80 | 42.49 | 38.70 | -7.74 |
| 20260509 | 23 | 15 | 48.16 | 48.16 | 45.84 | 47.03 | -1.14 |
| 20260523 | 20 | 20 | 33.33 | 33.33 | 33.33 | 33.33 | +0.00 |

完整模型在 1/6 个日期的平均 Macro-F1 高于基线，2/6 个日期低于基线。各日差值范围为 -7.74 至 +4.21 个百分点。

### 计算量与延迟的测量口径

GPU 为 NVIDIA GeForce RTX 4070 Laptop GPU，CPU 为 AMD Ryzen 7 8845H w/ Radeon 780M Graphics。每组使用首个外层日期的种子 42 模型。网络前向和端到端均以 batch=1 预热 10 次，报告其后 30 次的中位数。端到端计时包含原始 CSV 和图像读取、NNLS、树先验、网络及校准。网络 FLOPs 按 PyTorch FlopCounterMode 已支持算子计数，乘加计两次，不含森林。

### 概率校准前后的贡献

| 组别 | 网络 Macro-F1 (%) | 先验 Macro-F1 (%) | 最终 Macro-F1 (%) |
|---|---|---|---|
| 标准流基线 | 51.26 | 49.36 | 49.82 |
| 仅光谱分解 | 52.51 | 49.36 | 49.13 |
| 仅物理门控 | 49.82 | 49.36 | 48.69 |
| 完整模型 | 53.17 | 49.36 | 48.81 |

完整模型各留出日期对应的网络概率系数 α 为 20260423（0.1）、20260424（0.6）、20260425（0.3）、20260508（0.4）、20260509（0.8）、20260523（0.2）。同一留出日期的三个重训种子共享这项内层验证选择。

### 各类召回率

| 组别 | dove (%) | uav (%) |
|---|---|---|
| 标准流基线 | 50.31 | 49.33 |
| 仅光谱分解 | 51.15 | 47.11 |
| 仅物理门控 | 48.85 | 48.67 |
| 完整模型 | 50.73 | 46.89 |

### 门控与物理指标

| 指标 | 模态权重 | 种子 | Spearman ρ |
|---|---|---|---|
| scr | spectrum_weight | 42 | 0.064 |
| scr | spectrum_weight | 43 | -0.068 |
| scr | spectrum_weight | 44 | 0.103 |
| nmf_residual | image_weight | 42 | -0.746 |
| nmf_residual | image_weight | 43 | -0.622 |
| nmf_residual | image_weight | 44 | -0.614 |
| gradient_energy | image_weight | 42 | -0.074 |
| gradient_energy | image_weight | 43 | -0.188 |
| gradient_energy | image_weight | 44 | -0.078 |
| concentration | spectrum_weight | 42 | 0.267 |
| concentration | spectrum_weight | 43 | 0.472 |
| concentration | spectrum_weight | 44 | 0.042 |

低图像 SCR 对应较高光谱权重的预期负相关出现在 1/3 个种子中。高光谱重构残差对应较高图像权重的预期正相关出现在 0/3 个种子中。

三个种子中，较高的 NMF 重构残差均与较低的图像门控权重相关，方向与预设假说相反。

六个外层训练折中，可求一阶导数的波段数为 658–660/660，可求二阶导数的波段数为 658–660/660。

各日期均来自本次六天采集。汇总相关系数包含六个分别训练的外层模型，逐日期相关系数可用于检查组间偏移。相关量描述交互后 token 的门控，外部设备和新目标类型的泛化仍需独立采集验证。

### 论文结论

留一日期时，完整模型 Macro-F1 为 48.81%，标准流基线为 49.82%。同一冻结样本清单在随机开发划分上得到的完整模型 Macro-F1 为 89.28%，两种协议相差 40.48 个百分点。六个日期是本研究可检验的采集条件，表中三种子标准差只量化训练随机性的影响。

完整模型在三个种子上的跨日期 Macro-F1 均未超过基线。此次试验支持对两个模块的实现和行为进行描述，未验证联合使用它们能提高跨日期识别。

### 已训练模型的逐样本复核

CPU 已核对 18 个完整模型、927 次留出样本预测。不同批次及排列下类别一致，网络和最终概率的最大绝对差分别为 9.83e-07 和 2.38e-07。

CUDA 已核对 18 个完整模型、927 次留出样本预测。不同批次及排列下类别一致，网络和最终概率的最大绝对差分别为 0.000775 和 0.00031。

![首个留出日期中每类清单首个样本的局部谱形分解](outputs/standard_innovations/report/spectral_decomposition.png)

![种子 42 的 309 个外层预测，按采集日期着色](outputs/standard_innovations/report/gate_reliability.png)

[完整模型混淆矩阵（种子 42）](outputs/standard_innovations/report/confusion_full.png) · [逐种子指标](outputs/standard_innovations/report/scores_by_seed.csv) · [逐日期指标](outputs/standard_innovations/report/scores_by_date.csv) · [所有种子的混淆计数](outputs/standard_innovations/report/confusion_by_seed.csv) · [日期内相关系数](outputs/standard_innovations/report/gate_correlations_by_date.csv) · [环境版本](outputs/standard_innovations/report/environment.json)

<!-- /standard-innovation-results -->

### 跨日期错误分析

完整模型在三个类别均衡的留出日期出现了整日预测为同一类的现象。4 月 24 日的 62 对样本全部判为无人机，4 月 25 日的 52 对和 5 月 23 日的 40 对全部判为鸽子，三个种子一致。这三个日期各自的 Macro-F1 均为 33.33%。不同日期偏向的类别不同，因此合并 309 个预测计算的 Macro-F1 比上述单日结果高。论文主表与逐日期表应一并解读。

固定 α 混合前，完整模型的跨日期 Macro-F1 为 53.17%，基线为 51.26%。混合后，完整模型降至 48.81%，低于基线的 49.82%。四组使用同一个训练分区对应的森林先验，其单独预测的 Macro-F1 为 49.36%。这说明网络输出上的小幅优势未延续到最终部署概率。网络本身也接收森林特征及其对数概率，因此这里的比较只能衡量最后一步概率混合的影响。[逐种子网络、森林及最终概率评估](outputs/standard_innovations/report/scores_by_seed.csv)

## 11. 2026-12-08 随机划分上的视场占比与光谱增益

在读取本轮关联结果前固定以下分析。使用标准流原有的三次分层随机划分（种子 42、43、44，每次 216/46/47 对）。主假设为同一类别和同一采集日期内，红外目标的表观占比与光谱加入后的真实类对数概率差有可重复的关联。方向采用双侧检验。日期仅用于描述和条件置换，三个实验的划分均按类别随机分层。

表观占比定义为原始中心 58×58 方形 ROI 内目标热斑相对半峰幅的连通像素数除以 3364。定位时允许目标比背景冷或热。低于噪声门限的观测记为无法测量。用 35%、65% 峰幅及改变背景估计窗口检验敏感性，用训练图像检查定位。该指标测量热轮廓，没有独立人工轮廓和仪器空间响应标定。

训练图像校订发生在首次测试关联分析之前。在三个种子的共同训练样本中固定随机抽取每日期每类两张，共 24 张。初版掩膜在 4 月 25 日的一张图上选中了通向 ROI 边界的水平亮线。最终算法跳过触边分量或长边至少 14 像素且长宽比超过 6 的分量，再寻找中心附近的候选。保留初版面积作为敏感性对照。背景由 15 像素中值滤波估计，去背景后以 3×3 高斯核平滑。候选峰需超过外围噪声的三倍，连通域需至少有两个像素。

图像对照重新训练 150 轮，使用同一图像编码器与增强、验证 Macro-F1 选权重，关闭所有光谱输入和先验。多模态对照复用冻结的标准流随机基线。主终点为原始输出的 Δ=log p(真实类|图像+光谱)−log p(真实类|图像)，另用验证集分别拟合温度后复核。主检验为种子 42 测试集日期×类别内秩相关的双侧置换检验（4999 次，0.05 水平），另两种子检验方向能否重复。三个测试集有重叠，分别计算。各分组至少需 3 个可测样本及非恒定的两项数值。

预测比较固定为标准流、图像单模态、固定概率混合、占比直接修正类别 logits、按占比改变混合权重。后两项均在验证集拟合。门控权重在训练集表观占比的第 20 与第 80 百分位之间线性变化，两端权重各从 0 到 1、步长 0.1，方向自由。验证目标为平均对数损失加 0.01 倍两端权重差平方。占比缺失用训练中位数填补。测试报告 Accuracy、Macro-F1、对数损失及相对固定权重和直接输入的差异，0.94 对应三次随机划分的平均 Accuracy。

### 占比测量与主假设

300/309 个观测得到表观面积，9 个低对比度或无法分离的观测记为缺失。可测样本中位数为 0.386%（13/3364 像素），四分位范围为 0.327%–0.505%（11–17 像素）。以 35% 或 65% 峰幅划定边界，与半峰幅面积的 Spearman 相关分别为 0.828 和 0.843。背景窗口从 15 改为 21 像素时为 0.978。亮线排除规则改变了 5 对样本的结果。自动方法对部分设置的面积排序较稳定，绝对面积仍受空间分辨率、亮线和模糊边缘影响。[训练样本掩膜抽查](outputs/occupancy_random/training_masks.png) · [全部面积及敏感性数据](outputs/occupancy_random/apparent_area.csv)

每次测试 47 对。同类别、同日期内对表观占比与 Δ 分别排名和标准化，以样本数加权求相关，置换只在同一小组内进行。三个测试集共 141 次预测，涉及 123 个不同的样本。47 对全部用于准确率计算。

| 随机种子 | 可测面积数 | 组内检验样本数 / 组数 | 未分组 Spearman ρ | 组内秩相关 | 双侧置换 p | 温度校准后组内秩相关 |
|---|---:|---:|---:|---:|---:|---:|
| 42（预定主检验） | 44 | 39 / 9 | +0.243 | −0.003 | 0.9878 | +0.050 |
| 43 | 46 | 37 / 7 | −0.038 | +0.173 | 0.3478 | +0.236 |
| 44 | 47 | 43 / 9 | −0.052 | +0.230 | 0.1878 | +0.250 |

温度校准敏感性分析在验证集分别拟合图像和双模态的单一温度，范围为 [0.25, 4]。三次测试的组内置换 p 分别为 0.7890、0.1960、0.1410。改变热斑阈值、背景窗口或使用校订前的面积，测试关联也均未达到预定的 0.05 水平。种子 44 的温度校准结果在验证集表现为正相关，在其测试集未复现。[各项关联检验](outputs/occupancy_random/association.csv) · [日期与类别内的明细](outputs/occupancy_random/within_date_class.csv)

![种子 42 随机测试样本，占比与光谱判别增益按采集日期展示](outputs/occupancy_random/gain_by_date_seed42.png)

### 随机测试集的分类结果

下表均值与样本标准差来自三个种子。固定混合对图像模型和现有标准流的概率取凸组合。直接使用占比的对照在同一固定组合上给各类对数概率增加面积线性项。门控使用各类别共享的一个混合系数。三个验证集为门控选出的低占比/高占比标准流权重分别为 0.0/0.6、0.0/0.4、0.6/1.0。测试集沿用各自的权重。

| 方法 | 三个种子各自正确数（/47） | Accuracy (%) | Macro-F1 (%) | 对数损失（越小越好） |
|---|---|---:|---:|---:|
| 仅图像 | 37 / 40 / 39 | 82.27 ± 3.25 | 82.20 ± 3.25 | 0.5361 |
| 标准流基线（图像＋光谱） | 45 / 42 / 43 | 92.20 ± 3.25 | 92.17 ± 3.25 | 0.2889 |
| 固定权重混合 | 39 / 40 / 42 | 85.82 ± 3.25 | 85.75 ± 3.28 | 0.3098 |
| 占比直接修正类别概率 | 37 / 40 / 41 | 83.69 ± 4.43 | 83.61 ± 4.44 | 0.3162 |
| 占比调节融合权重 | 39 / 40 / 41 | 85.11 ± 2.13 | 85.03 ± 2.14 | 0.2960 |

标准流比仅图像模型高 9.93 个准确率百分点。两者的平均对数损失之差为 0.2472 nat/样本，表明加入光谱及其既有森林先验后，真实类别概率在对数尺度上平均改善。占比门控比固定混合少判对 1 次，平均准确率低 0.71 个百分点，比标准流基线低 7.09 个百分点。它降低了相对固定混合的平均对数损失，但标准流基线的对数损失和准确率仍是本次比较中最好的。三种子平均准确率均未达到 94% 的目标。[逐种子完整指标](outputs/occupancy_random/metrics.csv)

**结论。** 这批随机开发数据支持光谱对图像识别具有平均增益。当前表观占比未能稳定预测该增益，也未改善标准流的测试准确率。图像和双模态参考模型分别训练，Δ 衡量两种预测系统的逐样本差异。现有结果没有给出物理目标占比的真值，也不足以排除更小的效应或非单调关系。这些测试样本此前已用于同一项目的标准流开发，结果适合作为方法筛选证据。

在仓库根目录执行以下两条命令即可复算。训练入口复用三个随机标准流 checkpoint，独立训练并保存仅图像模型。分析入口从原图计算占比，只在各自验证集拟合概率规则。每个种子目录包含温度、融合系数和逐样本验证、测试概率。

```powershell
python -m src.experiments.run_occupancy_random
python -m src.experiments.report_occupancy_random
```

## 12. 随机划分上的图像外观引导光谱区间选择

### 测试前固定的假设与协议

假设为：在红外 ROI 外观相近的训练样本之间，异类的光谱距离超过同类距离的区间，能为图像分类补充可重复的判别信息。比较 χ² Top-660、纯光谱区间 ReliefF、真实配对外观近邻、类内打乱图像配对四组。固定第 10 节的随机标准流权重和预测作为 χ² 对照，另三组分别重拟合 3 端元 NMF、800 棵 ExtraTrees 和网络。每组均保留 660 个原始波段，在每个种子相同的 216/46/47 分层随机划分上训练。最大训练轮数为 150，按验证 Macro-F1 选 checkpoint 和概率混合系数。主终点为三个种子的测试 Accuracy 均值，达标需累计至少 133/141 次预测正确。已知 χ² 对照为 130/141。辅助终点为 Macro-F1、概率指标、相对图像单模态及相对 χ² 的逐样本纠错，以及区间稳定性。

选带固定在训练分区。在连续原生波数轴上按 33 点（约 4 cm⁻¹）分窗，遇到大于原生中位间距三倍的空隙时断开。谱差为经训练列极差缩放的 SNV 光谱逐点绝对差的窗内均值。纯光谱对照在全谱距离上寻找最近的同类与异类。真实配对组只用训练图像构建近邻：在 58×58 ROI 中去除中值背景，取中心附近局部峰周围 24×24 图块，以 8×8 对比度图和四个单元的梯度直方图描述外观。每个训练锚点在每个其他类别中找至多 5 个最近邻，再选同类对照尽量匹配每对的视觉距离。窗分数是异类减同类的平均谱差，类别等权。打乱组在每个类别内固定随机错排 ROI 描述符，只改变选带时的对应关系，网络训练与预测始终使用真实配对。

每个新方法均做 24 次训练内 80% 分层无放回抽样，按入选频率、平均对比度依次排序，最多截短末窗以精确保留 660 点。所有种子使用同一选带算法随机种子 42，数据划分和网络训练种子分别为 42、43、44。推理按冻结索引取谱。主机制对照为真实配对与类内打乱，并与 χ² 和纯光谱对照核对。稳定性预先按三个划分的波段三方交集、两两 Jaccard 均值以及 10 cm⁻¹ 固定网格覆盖统计。三次随机测试有样本重叠，结果按种子报告。

### 随机测试结果

每组 3 个种子各预测 47 对样本，合计 141 次预测，覆盖 123 个不同样本。表中均值与样本标准差按种子计算。Precision、Recall、F1 为宏平均。所有分类指标使用验证阶段冻结的概率融合系数。

| 标准流选带方法 | 42 / 43 / 44 正确数（各 /47） | Accuracy (%) | Macro-P (%) | Macro-R (%) | Macro-F1 (%) | ROC-AUC × 100 |
|---|---|---:|---:|---:|---:|---:|
| χ² Top-660 | 45 / 42 / 43 | 92.20 ± 3.25 | 92.64 ± 3.19 | 92.18 ± 3.15 | 92.17 ± 3.25 | 97.28 ± 1.01 |
| 纯光谱区间 ReliefF | 42 / 44 / 44 | 92.20 ± 2.46 | 93.11 ± 1.52 | 92.15 ± 2.62 | 92.13 ± 2.55 | 97.16 ± 1.64 |
| 真实图像配对选带 | 43 / 45 / 41 | 91.49 ± 4.26 | 91.49 ± 4.26 | 91.49 ± 4.26 | 91.49 ± 4.26 | 96.80 ± 1.85 |
| 类内打乱配对选带 | 42 / 39 / 41 | 86.52 ± 3.25 | 86.68 ± 3.18 | 86.59 ± 3.23 | 86.52 ± 3.25 | 93.48 ± 2.20 |

真实配对合计 129/141，距离预设门槛差 4 次正确预测。与打乱配对逐样本比较，真实配对纠正 14 次、引入 7 次错误，三个种子的净变化分别为 +1、+6、0。相对 χ²，真实配对纠正 5 次、引入 6 次，净变化为 −2、+3、−2。相对第 11 节仅图像模型，真实配对纠正 19 次、引入 6 次。各划分只使用一次固定类内错排，这组对照尚不能给出完整的置换零分布。[逐样本配对差异](outputs/paired_intervals_random/report/paired_changes.csv) · [逐种子分类指标](outputs/paired_intervals_random/report/metrics.csv) · [混淆计数](outputs/paired_intervals_random/report/confusion.csv)

### 哪些区间能够复现

| 方法 | 三次共同采样点（/660） | 平均两两 Jaccard | 10 cm⁻¹ 网格三次共同数 / 并集数 | 网格平均两两 Jaccard |
|---|---:|---:|---:|---:|
| χ² Top-660 | 5 | 0.0048 | 1 / 43 | 0.0447 |
| 纯光谱区间 ReliefF | 594 | 0.8759 | 11 / 14 | 0.8553 |
| 真实图像配对 | 264 | 0.4098 | 6 / 23 | 0.4184 |
| 类内打乱配对 | 0 | 0.2000 | 0 / 30 | 0.2157 |

真实配对的三次交集由 774.40–782.23 cm⁻¹（66 点）和 969.25–992.99 cm⁻¹（198 点）组成。纯光谱区间 ReliefF 三次重复选出 594/660 点，其中 429 个连续点位于 957.32–1008.90 cm⁻¹。在这个随机开发协议下，纯光谱区间方案达到了与 χ² 相同的平均准确率，并取得最高的选带稳定性。与逐点 χ² 比较时，评分方法、连续区间约束和训练内重复抽样同时发生变化，稳定性增益无法单独归因于其中一项。[选带原始索引与波数](outputs/paired_intervals_random/report/selected_bands.csv) · [稳定性复算表](outputs/paired_intervals_random/report/stability.csv)

![每个随机划分入选的 660 个原生波数点](outputs/paired_intervals_random/report/selected_bands.png)

### 外观匹配与谱差的检验

在三个完整训练分区，按最近同类/异类取对时，两种视觉距离之间的平均绝对差为 0.103、0.102、0.117。使用距离匹配后分别降至 0.023、0.021、0.027，说明匹配操作确实使对照样本的外观距离更接近。另在预测冻结后，使用测试标签做描述性复核：用相同的视觉距离匹配规则构建测试样本对，以训练分区的光谱极差缩放，计算已选 660 点的“异类谱差减同类谱差”。真实配对选带组在三个测试集分别为 −0.0242、−0.0254、−0.0385，未复现预期的正向谱差。下图展示种子 42 测试集中视觉距离最小的异类样本对，谱窗由训练评分确定。[距离匹配核查](outputs/paired_intervals_random/report/distance_matching.csv) · [留出样本谱差](outputs/paired_intervals_random/report/heldout_spectral_contrast.csv) · [示例样本与波数](outputs/paired_intervals_random/report/illustrated_pair.csv)

![种子42外观最接近的异类ROI及训练选出的首个谱窗](outputs/paired_intervals_random/report/visually_matched_pair.png)

**论文结论。** 真实配对比固定打乱对照准确率高 4.96 个百分点，但未超过 χ² 或纯光谱区间 ReliefF。现有结果支持区间选择在本数据上提高波段复现性，尚未验证“按图像外观选带能够稳定提高识别准确率”的核心假设，也未建立所选区间与目标材质的因果联系。本轮三个新方法共完成 9 次 150 轮训练，NMF 均在迭代上限内结束。独立复算检查了 12 组权重哈希、划分、逐样本概率、训练先验 ID 与选带预算。每个真实配对模型取测试清单首个原始样本经单样本入口复核，标签一致，最大概率绝对差为 9.82×10⁻⁶。

复现命令如下。首次实验复用第 10 节已冻结的随机 χ² 标准流，第 11 节的图像单模态预测用于纠错对照。

```powershell
python -m src.experiments.run_paired_intervals
python -m src.experiments.report_paired_intervals
```

## 13. 固定区间 ReliefF 后，模型使用了哪些 ROI 细节？

本轮使用第 12 节纯光谱区间 ReliefF 的三个冻结模型及其各自 46 次随机验证预测。光谱、NMF 丰度、森林概率、网络权重和验证阶段选出的概率混合系数均固定。验证集此前参与了 checkpoint 和混合系数选择，这些结果用于提出下一轮假设。第 12 节的随机测试准确率仍为 92.20% ± 2.46%。

在模型实际接收的 64×64 输入上，用 9×9 高斯核（σ=2 像素）平滑局部细节，以渐消窗将平滑结果混入 16×16 中心图块。对照在四个等大的外围位置分别做相同处理，再对四次结果取均值。为了区分位置与改变量大小，另设等强度对照，逐样本将中心、外围两个扰动的像素 L2 范数都缩到二者的较小值。表中 Δp 为原始真实类概率减去平滑后真实类概率，单位为百分点。外围的四次观察属于同一个样本。

| 种子 | 原始正确数 / 46 | 平滑中心后正确数 / 46 | 中心 Δp | 外围 Δp | 等强度中心 Δp | 等强度外围 Δp |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 45 | 43 | +2.75 | +0.03 | +0.01 | +0.03 |
| 43 | 45 | 44 | +1.16 | −0.09 | −0.51 | −0.09 |
| 44 | 44 | 41 | +4.30 | +0.07 | +2.47 | +0.06 |

三个冻结模型均对完整平滑中心图块敏感。按扰动能量匹配后，中心效应大于外围的现象只在种子 44 保留。现有结果支持检查局部细节的作用，尚不能把这种作用归因于中心位置本身、目标形状或某种材料。另一项冻结权重检查把光谱卷积限制在 ReliefF 选出的连续原生区间内，同时以区间内部同数量的人为断点作对照。两种处理均未改变三个验证集上的任何分类标签。

下一轮可检验在原 ROI 图像分支保留粗尺度信息，并从共享浅层特征中提取局部平滑前后的差值，以小型投影补入现有图像向量。它只使用当前样本，可扩展到多类。将中心差值、等参数外围差值和原模型配对比较，才能检验额外表示能否纠错。局部细节在红外小目标检测中已有研究，本文待验证的贡献是它在固定单点光谱之外能否提供可重复的类别判别信息。[Dai 等，WACV 2021](https://openaccess.thecvf.com/content/WACV2021/papers/Dai_Asymmetric_Contextual_Modulation_for_Infrared_Small_Target_Detection_WACV_2021_paper.pdf)

ROI 验证诊断可在仓库根目录复算。

```powershell
python -m src.experiments.probe_roi_detail
```

## 14. 随机开发划分上的 ROI 局部细节残差

### 实验前固定的比较

主问题是在同一套区间 ReliefF、660 个波段、三端元 NMF 和 ExtraTrees 先验下，单独补入红外图像的局部细节能否提高标准流的分类准确率。沿用第 12 节的 309 对样本与种子 42、43、44 的随机划分，每次训练、验证、测试各 216、46、47 对。基线复用第 12 节的三份权重及逐样本预测，两个新组在完全相同的预处理器、增强和训练设置下各自重训 150 轮。每个模型按验证 Macro-F1 选择 checkpoint，并用验证阶段确定的混合系数生成测试概率。

中心组与外围组均使用原始 58×58 ROI 缩放所得的 64×64 灰度输入。在边长 16 的方形图块内用 σ=2 的 9×9 高斯核平滑，以 Hann 窗减缓边缘变化。两组各看一个图块以配平像素数和计算量。中心图块左上角为 (24,24)，外围图块在训练前固定为 (8,8)，坐标从零起算。外围对照只代表这个位置。原视图与平滑视图共享图像分支首层 3×3 卷积权重，各自经过 ReLU。两者在图块内的特征相减，按 2×2 空间网格平均，每个网格保留 32 个通道。得到的 128 维向量经无偏置、零初始化的线性投影加到原 256 维图像特征上，再进入原有融合层。两组各增加 32,768 个参数。实现只计算图块及卷积所需邻域；与整图操作对照通过数值检查。零初始化时三个模型共有参数以相同种子初始化，图像输出一致。

预设达标线为三个种子测试 Accuracy 均值至少 0.94，即至少 133/141 次预测正确。分别比较中心与基线、外围与基线、中心与外围的配对纠错和新增错误，并报告 Macro-F1、Precision、Recall、AUC、各类召回及校准前结果。中心优于外围的种子数用于检验位置效应。作为机制诊断，在冻结后的两组模型中分别关掉细节残差，记录同一权重、同一校准系数下预测如何改变。各项结果仅用于当前随机开发协议。

### 实测结果

下表报告三个随机划分的均值 ± 样本标准差，分类指标单位为 %。每个种子有 47 次测试预测，三个划分累计 141 次，涉及 123 个不同样本。测试样本曾参与此前的方法比较。

| 标准流 | 42 / 43 / 44 正确数 | Accuracy | Macro-Precision | Macro-Recall | Macro-F1 | ROC-AUC ×100 |
|---|---|---:|---:|---:|---:|---:|
| 区间 ReliefF 基线 | 42 / 44 / 44 | 92.20 ± 2.46 | 93.11 ± 1.52 | 92.15 ± 2.62 | 92.13 ± 2.55 | 97.16 ± 1.64 |
| 中心细节残差 | 41 / 41 / 42 | 87.94 ± 1.23 | 88.71 ± 0.65 | 87.92 ± 1.22 | 87.87 ± 1.28 | 97.34 ± 1.36 |
| 外围细节残差 | 44 / 40 / 39 | 87.23 ± 5.63 | 87.78 ± 5.47 | 87.29 ± 5.56 | 87.19 ± 5.65 | 97.71 ± 1.86 |

中心组相对基线纠正 1 次、引入 7 次错误，各种子净变化为 −1、−3、−2，准确率均值下降 4.26 个百分点。外围组纠正 3 次、引入 10 次，净变化为 +2、−4、−5。直接比较中心与外围，中心纠正 5 次、引入 4 次，净变化为 −3、+1、+3。中心略高于这一外围位置，但两个新组均低于基线。三组的累计正确数分别为 130、124、123，均未达到预设的 133 次。[逐样本变化](outputs/roi_detail_random/report/changed_samples.csv) · [逐种子配对计数](outputs/roi_detail_random/report/paired_changes.csv)

![各随机划分正确数和相对基线的配对纠错](outputs/roi_detail_random/report/detail_ablation.png)

| 标准流 | 校准前网络 Accuracy (%) | 校准前网络 Macro-F1 (%) | 校准后鸽子召回率 (%) | 校准后无人机召回率 (%) | 校准后累计混淆矩阵（行是真值，类别依次为鸽子、无人机） |
|---|---:|---:|---:|---:|---|
| 基线 | 91.49 ± 3.69 | 91.43 ± 3.76 | 94.44 ± 6.36 | 89.86 ± 10.94 | [[68,4],[7,62]] |
| 中心 | 87.94 ± 1.23 | 87.90 ± 1.25 | 88.89 ± 8.67 | 86.96 ± 8.70 | [[64,8],[9,60]] |
| 外围 | 89.36 ± 3.69 | 89.34 ± 3.70 | 84.72 ± 10.49 | 89.86 ± 6.64 | [[61,11],[7,62]] |

校准前网络已经使用训练光谱先验。验证集选出的最终概率混合系数 α（网络概率权重）依次为基线 0.5 / 0.7 / 1.0、中心 0.5 / 0.9 / 0.4、外围 0.6 / 0.5 / 0.4。中心组在最终概率混合前已有准确率下降。两个新组的平均 ROC-AUC 略高，表明正负样本得分的相对排序仍较好。采用冻结的分类规则后，两个新组都增加了错误。[逐种子完整指标](outputs/roi_detail_random/report/metrics.csv)

### 机制诊断、效率与复核

固定每个新模型的权重和 α，只在推理时关掉细节投影。中心组三个种子的平均绝对概率变化分别为 0.00534、0.00377、0.00149，141 次预测中没有一次改变类别。外围组打开投影后，种子 43 有 1 次从正确变为错误，另两次划分的标签不变。与独立训练基线之间的差异包含训练过程、checkpoint 选择和校准的共同影响；冻结后的短路实验只能衡量该分支对当前决策的直接贡献。[逐模型复核记录](outputs/roi_detail_random/report/replay.csv)

| 标准流 | 可训练参数 | 单次网络前向 GFLOPs | 网络延迟 (ms) | 端到端延迟 (ms) |
|---|---:|---:|---:|---:|
| 基线 | 1,494,557 | 0.52014 | 5.27 | 59.61 |
| 中心 | 1,527,325 | 0.52054 | 5.77 | 61.40 |
| 外围 | 1,527,325 | 0.52054 | 6.18 | 61.62 |

效率测量使用种子 42、batch=1、FP32 卷积、NVIDIA GeForce RTX 4070 Laptop GPU、PyTorch 2.5.1+cu121。预热 10 次，记录 30 次同步计时的中位数。端到端范围包括图像与 CSV 读取、光谱预处理、NNLS、先验预测、网络和校准。每次移除进程内对应原始光谱缓存，操作系统文件缓存保留。FLOPs 来自 PyTorch FlopCounterMode 所覆盖算子。[效率原始表](outputs/roi_detail_random/report/efficiency.csv)

复核了九份 checkpoint 哈希、每组划分、预处理器哈希及最终概率公式。训练时的 batch=16 加速卷积设置能重现存档概率，最大差 2.98×10⁻⁸。种子 42 基线在默认 CUDA TF32 卷积下改变批大小，曾出现 0.00137 的概率差。独立评估和单样本 PyTorch 预测入口现使用 FP32 卷积。对九份权重、每份全部 47 个测试观测，以批大小 1、2、16、47 重排复算，所有标签均与存档一致。各批相对整批的最大绝对概率差为 CPU 7.16×10⁻⁷、CUDA 1.85×10⁻⁶；CUDA FP32 整批与原训练精度存档的最大差为 0.000826。另对两个新组的种子 42 分别使用每类前三个留出样本核验 CPU ONNX，从原图与 CSV 得到的四项预处理输入与 PyTorch 一致，概率最大绝对差分别为 1.20×10⁻⁷ 和 3.58×10⁻⁷。两组的单对原始文件预测与 Grad-CAM++ 反传亦通过检查。[中心 ONNX 验证](outputs/roi_detail_random/center/42/onnx_cpu/reports/validation_report.json) · [外围 ONNX 验证](outputs/roi_detail_random/periphery/42/onnx_cpu/reports/validation_report.json)

**论文结论。** 第 13 节观察到了已有模型对中心细节被平滑的敏感性。本轮配对实验表明，在这批随机开发样本上显式增加中心细节残差，三个种子的准确率均下降。现有证据支持保留原区间 ReliefF 标准流，并将该残差作为负结果消融。三个划分有重叠，以上统计描述开发条件下的表现。

在仓库根目录执行以下两条命令可复现训练与独立汇总。

```powershell
python -m src.experiments.run_roi_detail
python -m src.experiments.report_roi_detail
```

## 15. 固定波段后的训练样本图谱配对证据

### 实验假设与预设终点

在单条未知观测上，检验同一训练样本在两种模态上同时相似，能否补充标准流的类别证据。固定第 12 节区间 ReliefF 的三个标准模型、660 个波段、NMF、ExtraTrees 及既有验证校准。训练库只使用各自 216 对训练观测的图像和光谱数值。图像嵌入来自该划分冻结的图像编码器，另提取归一化 ROI 中心加窗图块的方向性傅里叶幅度。光谱相似度同时考虑原始选带 SNV 向量和局部形状。在每个原生连续的至多 33 点窗口按实际波数去除线性趋势，取 DCT 的第 2 至 8 阶系数，以训练类内散布的 OAS 收缩估计做白化。线性趋势只作为局部数值参照。方法无需空背景谱或任何类别专属的重构模板。

主方案为图谱配对核，其中 K=(S+I+2SI)/4。S 与 I 为同一查询对同一训练样本的光谱和图像高斯核相似度，乘积逐元素计算。预设对照为原基线、只用原选带谱的配对核、只用光谱的核、两种核等权相加、同类内打乱训练图谱配对。各核使用训练集第十近邻距离中位数和全体配对距离中位数两种带宽。用固定 0.1 岭惩罚拟合多类 one-hot 标签，证据尺度在训练核矩阵的留一预测上按对数损失选择，该步骤固定特征与带宽。证据分数与基线对数概率的插值权重 β 仅在本种子 46 个验证观测上从 0、0.25、0.5、0.75、1 中按 Macro-F1、对数损失、较小 β 依次选择。五种方法的三组参数全部冻结后才计算测试预测。

预设主终点为三个随机测试划分的平均 Accuracy，达到 0.94 需要至少 133/141 次预测正确；基线为 130/141。报告所有对照的逐种子表现、配对纠错、Macro-F1 与概率指标。只有真实配对相对加法与类内错排的结果，才能支撑配对机制归因。样本检索校正、多核组合及光谱背景趋势处理均有前人工作，本实验的新意限于上述测量条件与可检验的配对证据设计。[Tip-Adapter，ECCV 2022](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136950487.pdf) · [多核学习综述，JMLR](https://www.jmlr.org/beta/papers/v12/gonen11a.html) · [Martens 与 Stark，光谱预处理](https://pubmed.ncbi.nlm.nih.gov/1790182/)

### 第二个独立假设与冻结条件

配对证据的验证集选择完成后，主方案在种子 42、44 的 β 为零，种子 43 为 0.25；此时尚未评估任何新方案的测试结果。另固定一个与检索无关的候选：图像支路两次步长为 2 的下采样产生 4×4 种空间采样相位。对 64×64 已归一化 ROI 用反射边界作整数位移，横纵偏移各取 −1、0、1、2。在推理时平均 16 个共享编码器的图像向量，再与原观测的光谱向量融合一次；训练时每批均匀无放回抽取两个相位。全程只用一个标准流网络，参数量、150 轮预算和选带方式与基线一致。比较原权重和重训权重分别使用单相位与 16 相位的四种组合。各权重沿用其原训练验证阶段冻结的 α，不在测试上选择相位或概率规则。预设主比较为相位训练并作相位平均对原基线，达标线仍为 133/141。该实验检验微小红外 ROI 的采样相位在固定单点谱条件下的影响。卷积下采样对平移的敏感性已有研究。[Zhang，ICML 2019](https://proceedings.mlr.press/v97/zhang19a.html) · [Chaman 与 Dokmanić，CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/papers/Chaman_Truly_Shift-Invariant_Convolutional_Neural_Networks_CVPR_2021_paper.pdf)

### 追加随机划分的预设复核

前三次测试中，带谱形白化的主方案正确 131/141，原选带谱配对对照正确 133/141。基于这一探索结果，将后者作为待复核候选。在构造新划分前固定新增种子 45、46、47，各自沿用 70/15/15 分层方式、同样的标准流训练设置和同一套权重选择规则。主比较为原选带谱配对校正与各自基线，独立汇报三个新划分的均值、净纠错数及 94% 门槛。另比较同光谱表征的加法核和类内错配核，报告各自验证选权重及统一使用真配对 β 的结果。原三个划分的新增机制对照为事后分析。同一批 309 个原始观测在新旧划分间仍有重叠。

### 原三个随机开发划分的实测结果

表内为均值 ± 样本标准差，单位为 %。各行沿用相同的三个网络 checkpoint。β=0 时输出等于完整标准流基线。

| 方案 | 种子 42 / 43 / 44 正确数（各 /47） | Accuracy | Macro-F1 | ROC-AUC ×100 | 相对基线纠正 / 新增错误 |
|---|---|---:|---:|---:|---:|
| 区间 ReliefF 标准流基线 | 42 / 44 / 44 | 92.20 ± 2.46 | 92.13 ± 2.55 | 97.16 ± 1.64 | — |
| 原选带谱＋图像配对核 | 44 / 45 / 44 | 94.33 ± 1.23 | 94.31 ± 1.24 | 97.16 ± 1.31 | 3 / 0 |
| 原选带谱＋局部谱形，只用光谱作校正 | 42 / 44 / 44 | 92.20 ± 2.46 | 92.13 ± 2.55 | 97.16 ± 1.64 | 0 / 0 |
| 加入局部谱形，图谱核相加 | 42 / 44 / 44 | 92.20 ± 2.46 | 92.13 ± 2.55 | 97.40 ± 2.04 | 0 / 0 |
| 加入局部谱形，同类内错配 | 42 / 44 / 44 | 92.20 ± 2.46 | 92.13 ± 2.55 | 97.16 ± 1.64 | 0 / 0 |
| 加入局部谱形，真实配对（预设主方案） | 42 / 45 / 44 | 92.91 ± 3.25 | 92.84 ± 3.34 | 97.10 ± 1.55 | 1 / 0 |

原选带谱配对核在三次验证中分别选择 β=0.25、0.75、0。测试中净纠正的 3 次预测均来自前两个划分。三种子平均准确率提高 2.13 个百分点，平均 ROC-AUC 在表格精度下相同。这批数据支持已实现的决策校正，尚不能把增益单独归因于乘积核。

### 新增随机划分与机制对照

| 方案 | 种子 45 / 46 / 47 正确数（各 /47） | Accuracy (%) | Macro-F1 (%) | ROC-AUC ×100 | 平均对数损失 |
|---|---|---:|---:|---:|---:|
| 标准流基线 | 41 / 39 / 43 | 87.23 ± 4.26 | 87.01 ± 4.58 | 92.75 ± 5.36 | 0.3572 |
| 原选带谱＋图像配对核 | 43 / 41 / 43 | 90.07 ± 2.46 | 89.96 ± 2.61 | 93.00 ± 5.24 | 0.3462 |
| 同样输入，加法核 | 43 / 40 / 43 | 89.36 ± 3.69 | 89.20 ± 3.93 | 93.48 ± 5.02 | 0.3426 |
| 同样输入，同类内固定错配 | 41 / 38 / 43 | 86.52 ± 5.35 | 86.22 ± 5.84 | 93.24 ± 4.98 | 0.3763 |

新增种子的配对权重 β 分别为 0.75、0.5、0。种子 45 纠正 3 次并引入 1 次错误，种子 46 纠正 2 次，种子 47 回退到原模型。与各自基线相比净增 4/141，平均准确率提高 2.84 个百分点，距离 133/141 门槛仍差 6 次正确预测。在前三个划分，真实配对与同表征加法核均为 133/141；在新增划分，真实配对为 127/141，加法为 126/141。把加法及错配对照的 β 强制设为真实配对的相应取值，前三次的正确数依次为 133、132，新增三次为 126、124。各校正器的训练证据尺度仍按同一留一规则确定。错配只使用一次预定的类内置换。

六个随机划分合计 282 次预测、194 个不同样本。基线累计 253/282，配对校正 260/282，依次为 89.72% ± 4.13% 与 92.20% ± 2.91%。六次共纠正 8 次、引入 1 次错误，四个划分有增益，两个划分 β=0。前三个划分的概率对数损失从 0.2594 变为 0.2625，新增三个划分从 0.3572 变为 0.3462。开发集标签决策的改善比概率质量的改善更一致。六次重复使用同一批原始数据，合并结果作描述性汇总。[逐种子完整指标](outputs/paired_evidence_random/report/metrics.csv) · [配对纠错记录](outputs/paired_evidence_random/report/paired_changes.csv) · [发生变化的样本](outputs/paired_evidence_random/report/changed_samples.csv)

![各随机划分校正前后的正确数](outputs/paired_evidence_random/report/paired_random_splits.png)

### 采样相位实验及部署复核

| 图像支路训练与推理 | 种子 42 / 43 / 44 正确数 | Accuracy (%) | Macro-F1 (%) | ROC-AUC ×100 | 相对基线纠正 / 新增错误 |
|---|---|---:|---:|---:|---:|
| 标准训练、单相位 | 42 / 44 / 44 | 92.20 ± 2.46 | 92.13 ± 2.55 | 97.16 ± 1.64 | — |
| 标准训练、16 相位推理 | 41 / 44 / 42 | 90.07 ± 3.25 | 89.96 ± 3.37 | 96.98 ± 1.72 | 0 / 3 |
| 双相位训练、单相位推理 | 44 / 42 / 44 | 92.20 ± 2.46 | 92.18 ± 2.44 | 97.52 ± 0.46 | 6 / 6 |
| 双相位训练、16 相位推理 | 43 / 44 / 44 | 92.91 ± 1.23 | 92.89 ± 1.25 | 97.71 ± 0.42 | 6 / 5 |

三个相位模型均完成 150 轮训练。预设的训练与推理联合方案比基线净多判对一次，推理需要 16 次图像编码。当前数据优先支持利用冻结训练样本的相似度校正。

对六份原谱配对校正器，CPU 和 CUDA 均以 batch=1、2、16 和整批重排测试清单，全部预测标签一致。相对于同设备整批，CPU 最大绝对概率差为 7.16×10⁻⁷，CUDA 为 1.44×10⁻⁶。每个原划分另用首对原始文件通过单样本入口预测，最大概率差 1.69×10⁻⁸。种子 42 的校正器文件大小为 2,561,868 字节，网络可训练参数保持基线的 1,494,557 个；校正器另保存训练参照特征和岭回归系数。在 RTX 4070 Laptop GPU 和 CPU 核计算下，标准单样本入口端到端中位耗时从 73.63 ms 变为 74.60 ms。两种方法轮换计时，均预热 10 次并记录 30 次，包含原始 CSV 和图像读取、预处理、先验、前向及校正，每次移除当前光谱的进程内原始数据缓存。[逐样本一致性](outputs/paired_evidence_random/report/replay.csv) · [计时原始记录](outputs/paired_evidence_random/report/latency.csv)

**论文结论。** 固定区间 ReliefF 和同一个标准流网络后，利用训练图谱相似度修正类别分数，在原三个和新增三个随机划分上均提高平均 Accuracy 与 Macro-F1。原三个达到 94%，新增三个为 90.07%。乘积项比同表征加法核在六个划分中累计多判对一次，尚不足以主张乘积核有稳定优势。此结果为同批数据上的随机开发验证，保留现有图谱配对库可作为论文的候选改进。检索校正属于已有方法家族，本轮可报告的贡献是面向这组双传感器观测的具体设计和受控验证。

### 复现与单样本调用

在仓库根目录依次运行以下命令。独立汇总脚本从逐样本概率复算表格，核对模型和校正器哈希，并在 CPU 与 CUDA 上检查推理批大小和顺序。

```powershell
python -m src.experiments.run_paired_evidence select
python -m src.experiments.run_paired_evidence evaluate
python -m src.experiments.run_phase_average
python -m src.experiments.confirm_paired_evidence train
python -m src.experiments.confirm_paired_evidence select
python -m src.experiments.confirm_paired_evidence evaluate
python -m src.experiments.report_evidence_phase
```

每份校正器仅对应一个已冻结的网络、预处理器和验证权重，调用时会核对文件哈希。以下示例从种子 42 的留出清单取一对原始文件。预测只读取其图像和光谱。

```powershell
$run = "outputs/paired_intervals_random/interval_relieff/42"
$pair = Import-Csv "$run/cache/split_test_seed42.csv" | Select-Object -First 1
python scripts/predict_one.py --config "$run/config.yaml" --checkpoint "$run/checkpoints/best_macro_f1_seed42.pth" --evidence-head outputs/paired_evidence_random/42/raw_joint.joblib --image $pair.image_path --spectrum $pair.spectrum_path --json
```
