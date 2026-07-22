# Cursor Agent 项目实现说明：红外 ROI 图像与单点光谱深度融合目标识别

> 本文件用于在 Cursor 中指导 Agent 实现完整项目。  
> 项目目标是：基于红外图像中心 ROI 与单点红外光谱的深度融合，实现无人机与鸽子的目标类别识别，并保持后续扩展到多类别目标的能力。

> 更新说明：光谱不再统一对齐/重采样到 1024。当前采用 `[500,2500]` 波数范围内原始长度，约 16000 个波段；波段选择主实验参考已有实验结论，`top_k = 660`。


---

## 0. 当前已确认信息

### 0.1 任务类型

- 当前任务：二分类
  - 类别 0：鸽子
  - 类别 1：无人机
- 后续会增加类别，因此代码必须支持 `num_classes >= 2`，不能写死为二分类逻辑。
- 损失函数统一使用 `CrossEntropyLoss`，不要使用只适合二分类的 `BCEWithLogitsLoss`。

### 0.2 数据规模

- 当前每类约 160 个独立样本。
- 鸽子：160
- 无人机：160
- 样本是独立样本，不是连续帧抽样。
- 图像和光谱一一对应：
  - 1 张红外图像
  - 1 个光谱 CSV 文件
  - 1 个类别标签

### 0.3 图像数据

- 红外图像分辨率：640 × 512
- 红外相机视场：5.5° × 4.4°
- 图像为单通道灰度红外图像。
- 所有目标均位于视场中心附近，因为只有目标在光谱仪视场内时才能采集到有效光谱。
- 不需要设计目标检测、不需要判断目标是否在中心视场内。
- 图像分支固定使用中心 ROI，但需要保留 ROI 尺度消融实验。

### 0.4 光谱数据

- 光谱文件为 CSV。
- 光谱与图像一一对应。
- 光谱轴范围需要先进行对齐，然后限定在 `[500, 2500]`。
- 注意：用户确认 `[500, 2500]` 是 **波数范围**，属于红外波段。代码中不要写成 wavelength_nm。
- 即使 CSV 列名为 `SampleWave`，在本项目中也统一视作 `spectral_axis` 或 `wavenumber`。
- 建议单位在论文与图中写为 `cm^-1`，除非后续仪器说明中另有单位定义。

### 0.5 可解释性需求

需要做两类可视化，但不对每个样本都做，避免输出文件过大：

1. 图像分支中间层多通道 feature map 可视化  
   - 类似用户提供的 `image2d.encoder.stage3` 多通道激活图。
2. Grad-CAM / Grad-CAM++ 类别激活热力图  
   - 叠加到红外 ROI 或原图中心区域上。
   - 每类选取若干代表样本即可。

---

## 1. 项目建议名称

英文模型名建议：

```text
FOV-SUFMNet
Field-of-View Matched Spectral Unmixing Fusion Network
```

中文名称建议：

```text
视场匹配光谱解混融合网络
```

论文题目候选：

```text
Field-of-View Matched Infrared ROI and Single-Point Spectral Fusion Network for UAV Target Recognition
```

或：

```text
A Field-of-View Matched Infrared Image and Single-Point Spectral Fusion Method for Low-Slow-Small Target Recognition
```

---

## 2. 总体技术路线

整体流程：

```text
红外图像 640×512
    ↓
中心 ROI 裁剪，主尺度 58×58，消融尺度可设 48/58/64/72
    ↓
图像预处理与增强
    ↓
Image Encoder
    ↓
图像特征 F_img

光谱 CSV
    ↓
光谱轴检查与范围裁剪
    ↓
限定波数范围 [500, 2500]
    ↓
平滑 / 归一化 / 重采样
    ↓
波段选择
    ↓
光谱解混
    ↓
Spectral Encoder
    ↓
光谱特征 F_spec

F_img + F_spec
    ↓
Gated Cross-Attention Fusion
    ↓
Classifier
    ↓
类别预测
```

---

## 3. 推荐项目目录结构

请 Cursor Agent 按下面结构创建项目：

---

## 4. 配置文件设计

`configs/default.yaml` 建议包含：

```yaml
project:
  name: fov_sufmnet
  seed: 42
  device: cuda

data:
  root: data/raw
  metadata_csv: data/metadata.csv
  image_dir: data/raw/images
  spectrum_dir: data/raw/spectra
  image_exts: [".png", ".jpg", ".jpeg", ".tif", ".tiff"]
  spectrum_ext: ".csv"

  classes:
    - dove
    - uav

  num_classes: 2

split:
  method: stratified
  train_ratio: 0.7
  val_ratio: 0.15
  test_ratio: 0.15
  num_seeds: 3
  use_cross_validation: true
  k_folds: 5

image:
  original_width: 640
  original_height: 512
  camera_fov_h_deg: 5.5
  camera_fov_v_deg: 4.4
  spectrometer_fov_deg: 0.5
  roi_size: 58
  roi_ablation_sizes: [48, 58, 64, 72]
  resize_to: 64
  channels: 1
  normalize: zscore

spectrum:
  axis_name: wavenumber
  range_min: 500
  range_max: 2500

  # 重要：不要把光谱统一重采样到 1024。
  # 当前实验采用 [500,2500] 波数范围内的原始采样长度，约 16000 个波段。
  # 如果所有 CSV 的波数轴完全一致，则直接裁剪范围后使用原始长度。
  # 如果存在极小采样差异，先报警并记录；只有在无法组成批量张量时，才允许插值到“训练集参考波数轴”；不能为了方便而统一降采样到 1024。
  target_length: null
  expected_full_bands_after_crop: 16000
  csv_axis_column_candidates: ["SampleWave", "wavenumber", "Wavenumber", "wave", "x"]
  csv_value_column_candidates: ["SampleDN", "intensity", "Intensity", "dn", "y"]

  align_method: native
  allow_reference_axis_interpolation_if_needed: true
  reference_axis_source: train_first_sample
  smoothing:
    enabled: true
    method: savitzky_golay
    window_length: 11
    polyorder: 3

  normalization: snv
  minmax_for_chi2: true

augmentation:
  image:
    enabled: true
    random_shift_pixels: 4
    random_rotation_deg: 8
    random_scale_min: 0.9
    random_scale_max: 1.1
    brightness_contrast: true
    gaussian_noise: true
    gaussian_blur: true

  spectrum:
    enabled: true
    gaussian_noise_std: 0.005
    amplitude_scale_min: 0.95
    amplitude_scale_max: 1.05
    baseline_shift_std: 0.01
    axis_jitter_points: 2

band_selection:
  enabled: true
  method: chi2_attention
  candidate_methods: ["none", "pca", "chi2", "mutual_info", "learnable_attention", "chi2_attention"]

  # 用户已有先验实验：[500,2500] 波数范围内约 16000 个波段中，
  # 选择约 660 个波段时效果较好。因此主实验 top_k 设为 660。
  top_k: 660
  top_k_list: [128, 256, 512, 660, 768, 1024]
  fit_on_train_only: true

unmixing:
  enabled: true
  method: nmf
  n_components: 3
  n_components_list: [2, 3, 4, 5]
  fit_on_train_only: true
  append_abundance: true
  append_reconstructed_target: false

model:
  name: fov_sufmnet
  image_encoder: lightweight_resnet_cbam
  spectral_encoder: cnn1d_transformer
  fusion: gated_cross_attention
  feature_dim: 256
  dropout: 0.3

train:
  batch_size: 16
  epochs: 150
  lr: 0.0003
  weight_decay: 0.0001
  optimizer: adamw
  scheduler: cosine
  early_stopping_patience: 25
  label_smoothing: 0.05

metrics:
  - accuracy
  - precision
  - recall
  - macro_f1
  - confusion_matrix
  - auc

visualization:
  num_samples_per_class: 3
  include_misclassified: true
  feature_map_layers:
    - image2d.encoder.stage2
    - image2d.encoder.stage3
  feature_map_channels: 8
  gradcam_method: gradcamplusplus
  save_dpi: 300
```

---

## 5. 数据元信息文件 metadata.csv

请构建统一的 `metadata.csv`：

```csv
sample_id,image_path,spectrum_path,label,label_id,distance,angle,timestamp,scene_id
UAV_Ph4P_600_090_3065_20260523_165733050,data/raw/images/UAV_Ph4P_600_090_3065_20260523_165733050.png,data/raw/spectra/UAV_Ph4P_600_090_3065_20260523_165733050.csv,uav,1,600,090,20260523_165733050,scene_001
```

说明：

- `label_id` 必须由 `classes` 自动映射生成。
- 后续新增类别时，只需要更新 `classes` 或自动扫描标签。
- 如果文件名中无法解析 distance、angle、timestamp，则允许为空，但不要影响训练。

---

## 6. 数据划分原则

当前样本在数据定义上是独立样本，因此开发阶段可以使用分层随机划分。

但论文主结果还必须遵守第 28 节“严格逐样本部署与评估约束”。如果样本来自相同采集日期、场景、短时间段或连续实验条件，即使文件被定义为独立样本，也必须额外报告按采集会话/日期/场景分组的划分结果；普通分层随机划分只能作为开发或补充实验，不能单独证明跨场景泛化能力。

推荐两种实验报告方式：

### 6.1 主实验

```text
train : val : test = 70 : 15 : 15
```

并使用 3 个随机种子重复实验，报告：

```text
mean ± std
```

### 6.2 补充实验

使用 5-fold stratified cross validation。

### 6.3 注意事项

- 所有预处理器中需要“拟合”的模块只能在训练集上 fit。
- 禁止在全数据上先做波段选择、PCA、NMF，然后再划分数据。
- 正确顺序：

```text
先划分 train/val/test
再在 train 上 fit scaler / PCA / chi2 / MI / NMF
再 transform val/test
```

---

## 7. 图像预处理与 ROI 裁剪

### 7.1 主 ROI 尺寸计算

红外图像水平每像素视场：

```text
5.5° / 640 ≈ 0.00859375°/pixel
```

光谱仪视场 0.5° 对应：

```text
0.5° / 0.00859375° ≈ 58.18 pixels
```

垂直方向：

```text
4.4° / 512 ≈ 0.00859375°/pixel
0.5° / 0.00859375° ≈ 58.18 pixels
```

因此中心 ROI 使用：

```text
58 × 58
```

### 7.2 ROI 裁剪函数要求

实现函数：

```python
def crop_center_roi(image, roi_size=58):
    """
    image: np.ndarray, shape [H, W]
    return: np.ndarray, shape [roi_size, roi_size]
    """
```

输入图像尺寸通常为：

```text
H = 512
W = 640
```

中心位置：

```text
cx = W // 2
cy = H // 2
```

裁剪：

```text
x1 = cx - roi_size // 2
x2 = x1 + roi_size
y1 = cy - roi_size // 2
y2 = y1 + roi_size
```

### 7.3 ROI 消融实验

必须保留：

```text
ROI sizes = 48, 58, 64, 72
```

主实验使用 58。

消融目的：

- 验证视场匹配 ROI 的合理性。
- 证明中心 58×58 并非任意裁剪。
- 比较更小 ROI 是否丢失上下文，更大 ROI 是否引入背景干扰。

---

## 8. 图像增强策略

由于每类只有 160 个样本，需要数据增强，但目标很小，增强不能过强。

### 8.1 推荐增强

训练阶段动态增强：

```text
轻微平移：±4 px
轻微旋转：±8°
轻微缩放：0.9–1.1
亮度/对比度扰动
高斯噪声
轻微高斯模糊
```

### 8.2 不建议使用

不要在主实验中使用：

```text
大幅随机裁剪
强 CutMix
强遮挡
大角度旋转
强透视变换
```

原因：目标小，强增强可能破坏目标物理形态。

---

## 9. 光谱预处理

### 9.1 读取 CSV

实现函数：

```python
def read_spectrum_csv(path, axis_candidates, value_candidates):
    """
    return:
        spectral_axis: np.ndarray
        intensity: np.ndarray
    """
```

列名候选：

```text
axis: SampleWave, wavenumber, Wavenumber, wave, x
value: SampleDN, intensity, Intensity, dn, y
```

注意：

- 即使列名为 SampleWave，本项目中也按用户确认视作波数轴。
- 变量命名使用 `wavenumber` 或 `spectral_axis`，不要写成 `wavelength_nm`。

### 9.2 光谱轴检查与范围裁剪

本项目不要将光谱保留原始长度 点。当前实验结论表明，应保留 `[500,2500]` 波数范围内的原始采样长度，约 16000 个波段。

推荐处理方式：

```python
# 1. 读取 source_axis, source_intensity
# 2. 按 source_axis 排序
# 3. 使用 mask 裁剪 [500,2500]
mask = (source_axis >= 500) & (source_axis <= 2500)
axis_crop = source_axis[mask]
intensity_crop = source_intensity[mask]
```

批量训练要求所有样本裁剪后的长度一致。实现时应先检查：

```python
len(intensity_crop)
np.allclose(axis_crop, reference_axis, atol=axis_tolerance)
```

如果所有 CSV 的波数轴一致，则直接使用原始裁剪结果。只有在不同文件的波数轴存在极小差异、导致无法组成批量张量时，才允许插值到“训练集第一个样本的参考波数轴”。注意：此处不是插值到 1024，而是对齐到原始参考轴，长度仍约为 16000。

### 9.3 裁剪范围

必须限定：

```text
[500, 2500]
```

如果源光谱轴不是递增，需要先排序。

### 9.4 平滑

默认使用 Savitzky-Golay：

```text
window_length = 11
polyorder = 3
```

注意：

- window_length 必须为奇数。
- 如果光谱长度小于 window_length，需要自动调整。

### 9.5 归一化

推荐主实验使用：

```text
SNV 标准正态变量变换
```

SNV：

```text
x_norm = (x - mean(x)) / (std(x) + eps)
```

对于 χ² 波段选择，需要额外生成非负版本：

```text
x_chi2 = (x - min(x)) / (max(x) - min(x) + eps)
```

---

## 10. 光谱数据增强

训练阶段动态增强：

```text
高斯噪声扰动
整体幅值缩放
基线漂移
轻微波数轴抖动
```

建议默认参数：

```text
gaussian_noise_std = 0.005
amplitude_scale = 0.95–1.05
baseline_shift_std = 0.01
axis_jitter_points = ±2
```

说明：

- 光谱增强只用于训练集。
- 验证集和测试集禁止使用随机增强。
- 光谱增强不改变标签。

---

## 11. 波段选择设计

### 11.1 需要实现的方法

至少实现：

```text
none
pca
chi2
mutual_info
learnable_attention
chi2_attention
```

### 11.2 主实验方法

推荐主模型使用：

```text
χ² Top-K + Learnable Band Attention
```

即：

1. 先在训练集上用 χ² 筛选 Top-K 波段。
2. 再在网络中加入可学习 band attention，对筛选后的波段进一步加权。

由于主实验 `K=660`，代码中需要保存所选波段的原始索引和对应波数，便于后续绘制波段重要性图：

```python
selected_indices: np.ndarray  # shape [660]
selected_wavenumbers = full_axis[selected_indices]
```

### 11.3 Top-K 设置

用户已有实验先验：在 `[500,2500]` 波数范围内约 16000 个波段中，选择约 660 个波段效果较好。因此：

消融实验：

```text
K = 128, 256, 512, 660, 768, 1024
```

主实验：

```text
K = 660
```

### 11.4 数据泄漏风险

重点：χ²、MI、PCA 必须只在训练集上 fit。

正确流程：

```python
selector.fit(X_train, y_train)
X_train_sel = selector.transform(X_train)
X_val_sel = selector.transform(X_val)
X_test_sel = selector.transform(X_test)
```

### 11.5 保存波段选择结果

保存文件：

```text
outputs/figures/band_importance/selected_bands_seed_0.csv
outputs/figures/band_importance/selected_bands_seed_0.png
```

图中横轴为波数，纵轴为重要性或得分。

---

## 12. 光谱解混设计

### 12.1 默认方法：NMF

使用 NMF 是因为：

- 非负约束适合光谱强度。
- 小样本下实现简单、稳定。
- 可得到端元和丰度，便于论文解释。

### 12.2 推荐设置

```text
n_components = 3
```

消融：

```text
n_components = 2, 3, 4, 5
```

### 12.3 注意事项

NMF 需要非负输入。

如果前面使用 SNV，可能出现负数，因此 NMF 输入需要使用 min-max 版本：

```python
x_nmf = (x - min(x)) / (max(x) - min(x) + eps)
```

### 12.4 输出特征

NMF 输出：

```text
abundance vector: A, shape [n_components]
endmember matrix: E, shape [n_components, spectral_length]
reconstructed spectrum: X_hat = A @ E
```

模型输入建议：

```text
spectral branch input:
  selected spectrum
  + abundance vector
```

实现上可以：

- 光谱序列进入 1D-CNN/Transformer；
- abundance vector 经过 MLP；
- 两者 concat 后得到最终光谱特征。

### 12.5 NMF fit 范围

NMF 只能在训练集上 fit。

```python
nmf.fit(X_train_nonnegative)
A_train = nmf.transform(X_train_nonnegative)
A_val = nmf.transform(X_val_nonnegative)
A_test = nmf.transform(X_test_nonnegative)
```

---

## 13. 模型设计：FOV-SUFMNet

### 13.1 输入

```text
image_roi: [B, 1, 64, 64]
spectrum: [B, 1, K] 或 [B, 1, 1024]
abundance: [B, n_components]
```

主模型建议：

```text
image_roi = 中心 58×58 ROI resize/pad 到 64×64
spectrum = [500,2500] 范围内原始长度光谱，经过 Top-K 波段选择
abundance = NMF 解混丰度
```

注意：

- 主模型输入光谱长度为 `K=660`，来自波段选择后的结果。
- `Full spectrum` 对照实验输入约 16000 个波段，计算量较大。建议用 1D-CNN 的 stride/pooling 或 patch embedding 先降采样到较短 token 序列，再进入 Transformer；不要直接把 16000 个点作为 Transformer token。

### 13.2 图像分支

建议实现：

```text
Lightweight ResNet + CBAM
```

结构：

```text
Input: [B, 1, 64, 64]
Conv 3×3, 32
ResBlock 32
ResBlock 64, stride=2
ResBlock 128, stride=2
CBAM or SE
Global Average Pooling
Linear → 256
Output: F_img [B, 256]
```

如果 CBAM 实现麻烦，可以先实现 SE，再保留 CBAM 接口。

### 13.3 光谱分支

建议实现：

```text
1D-CNN + Transformer Encoder
```

结构：

```text
Input: [B, 1, K]
Conv1d 1→32
Conv1d 32→64
Conv1d 64→128
TransformerEncoder
Global Average Pooling
Linear → 256
```

abundance 分支：

```text
abundance [B, n_components]
MLP → 64
concat with spectral feature
Linear → 256
Output: F_spec [B, 256]
```

### 13.4 融合模块

需要实现多种融合，方便消融。

#### 13.4.1 concat fusion

```text
F = concat(F_img, F_spec)
MLP classifier
```

#### 13.4.2 late fusion

```text
logits = alpha * logits_img + (1 - alpha) * logits_spec
```

#### 13.4.3 gated fusion

```text
gate = sigmoid(MLP(concat(F_img, F_spec)))
F = gate * F_img + (1 - gate) * F_spec
```

#### 13.4.4 gated cross-attention fusion

主模型使用。

简化实现思路：

```text
将 F_img 和 F_spec 投影成 token
tokens = [img_token, spec_token]
MultiHeadAttention(tokens)
得到增强后的 img/spec token
gate = sigmoid(MLP([img_token, spec_token]))
fused = gate * img_token + (1-gate) * spec_token
classifier
```

不要一开始写过于复杂的 cross-attention，先保证稳定可训练。

### 13.5 分类头

```text
Linear 256→128
GELU
Dropout 0.3
Linear 128→num_classes
```

---

## 14. 对比实验模型

建议全部在当前项目中实现简化版，保证训练流程统一。不要直接拼多个外部项目。

### 14.1 传统机器学习基线

使用 scikit-learn 实现：

```text
SVM + spectrum
Random Forest + spectrum
KNN + spectrum
PCA + SVM
χ² selected spectrum + SVM
NMF abundance + SVM
```

### 14.2 单模态深度学习基线

```text
MLP + spectrum
1D-CNN + spectrum
Spectral Transformer + spectrum
Lightweight ResNet + ROI
ResNet18 + ROI
```

### 14.3 多模态融合基线

```text
Image Encoder + Spectral Encoder + concat
Image Encoder + Spectral Encoder + late fusion
Image Encoder + Spectral Encoder + gated fusion
Image Encoder + Spectral Encoder + attention fusion
```

### 14.4 主模型

```text
FOV-SUFMNet:
ROI image branch
+ wave-number aligned selected spectrum
+ NMF abundance
+ gated cross-attention fusion
```

### 14.5 关于开源代码

实现策略：

- 简单模型自己写。
- ResNet 可以使用 torchvision。
- 如果需要 EfficientNet/MobileNet，可以使用 timm，但不是必须。
- Grad-CAM 可以参考 `pytorch-grad-cam` 的接口，也可以自己实现简化版。
- 光谱 Transformer、MFT、SpectralFormer 可以参考开源思路，但不建议整套搬进项目。
- 论文中对比模型要保证公平：相同数据划分、相同训练轮数、相同增强策略、相同评价指标。

---

## 15. 消融实验设计

### 15.1 ROI 尺度消融

```text
48×48
58×58
64×64
72×72
```

记录：

```text
Accuracy
Macro-F1
Recall
Precision
```

预期论文解释：

```text
58×58 与光谱仪视场物理匹配，因此能在保留目标空间结构的同时减少背景干扰。
过小 ROI 可能丢失目标边缘信息，过大 ROI 可能引入背景噪声。
```

### 15.2 波段选择消融

```text
Full spectrum, approximately 16000 bands
PCA
χ² Top-K
MI Top-K
Learnable Attention
χ² Top-K + Attention
```

K 值：

```text
16, 32, 64, 128
```

### 15.3 光谱解混消融

```text
without unmixing
NMF abundance only
selected spectrum + abundance
selected spectrum + abundance + reconstructed spectrum
```

### 15.4 融合方式消融

```text
concat
late fusion
gated fusion
cross-attention
gated cross-attention
```

### 15.5 模态贡献消融

```text
image only
spectrum only
image + raw spectrum
image + selected spectrum
image + selected spectrum + unmixing
full proposed model
```

### 15.6 数据增强消融

```text
without augmentation
image augmentation only
spectrum augmentation only
image + spectrum augmentation
```

---

## 16. 评价指标

必须输出：

```text
Accuracy
Precision
Recall
Macro-F1
Confusion Matrix
AUC
```

建议输出：

```text
Params
FLOPs
Inference time
```

小样本任务必须报告：

```text
mean ± std
```

推荐表格：

```text
Method | Accuracy | Precision | Recall | Macro-F1 | AUC | Params
```

---

## 17. 可解释性可视化

### 17.1 图像中间层多通道 feature map

目标：生成类似用户提供的图：

```text
image2d.encoder.stage3
ch1 ch2 ch3 ... ch8
```

实现方法：

- 使用 PyTorch forward hook。
- 指定层名，例如：
  - `image2d.encoder.stage2`
  - `image2d.encoder.stage3`
- 提取输出张量：
  - shape `[B, C, H, W]`
- 选取前 8 个通道或激活强度最高的 8 个通道。
- 每个通道单独归一化到 `[0,1]` 后画图。
- 每类选 3 个代表样本。
- 可额外选误分类样本。

保存路径：

```text
outputs/figures/feature_maps/
```

文件名示例：

```text
featuremap_uav_sample001_stage3.png
featuremap_dove_sample023_stage3.png
```

### 17.2 Grad-CAM / Grad-CAM++

目标：

- 解释模型分类时图像分支关注的位置。
- 对小目标任务建议优先尝试 Grad-CAM++。
- 如果 Grad-CAM++ 不稳定，再用 Grad-CAM。

实现建议：

- 对主模型的图像分支最后一个卷积层做 Grad-CAM。
- 多输入模型调用方式：
  - 输入 `image_roi`
  - 输入 `spectrum`
  - 输入 `abundance`
  - 对目标类别 logit 反向传播
  - 只取图像分支目标层梯度和激活
- 将 CAM resize 到 ROI 尺寸。
- 叠加到 ROI 图像上。
- 可再把 ROI 位置映射回原图中心区域，生成全图展示。

保存路径：

```text
outputs/figures/gradcam/
```

文件名示例：

```text
gradcam_uav_sample001_correct.png
gradcam_dove_sample023_correct.png
gradcam_uav_sample044_wrong_as_dove.png
```

### 17.3 光谱可解释性

必须画：

```text
原始/预处理光谱曲线
被选择波段位置
band attention 权重
NMF 端元曲线
NMF 丰度柱状图
```

保存路径：

```text
outputs/figures/band_importance/
outputs/figures/spectra/
```

### 17.4 可视化样本数量控制

为了避免文件过大：

```text
每类正确分类样本 3 个
每类误分类样本最多 2 个
只画主模型
只画 stage2/stage3
只画前 8 个通道或 top-8 激活通道
```

---

## 18. 训练策略

### 18.1 小样本训练建议

```text
batch_size = 16
epochs = 150
optimizer = AdamW
lr = 3e-4
weight_decay = 1e-4
scheduler = CosineAnnealingLR
early_stopping_patience = 25
dropout = 0.3
label_smoothing = 0.05
```

### 18.2 随机种子

必须固定：

```python
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
```

### 18.3 保存模型

保存：

```text
best_macro_f1.pth
last.pth
```

以 `Macro-F1` 作为主选择指标。

---

## 19. 训练脚本接口

建议命令：

```bash
python scripts/prepare_data.py --config configs/default.yaml
python scripts/train_main.py --config configs/default.yaml
python scripts/eval_main.py --config configs/default.yaml --checkpoint outputs/checkpoints/best_macro_f1.pth
python scripts/visualize_main.py --config configs/default.yaml --checkpoint outputs/checkpoints/best_macro_f1.pth
```

消融：

```bash
python src/experiments/run_ablation_roi.py --config configs/default.yaml
python src/experiments/run_ablation_band.py --config configs/default.yaml
python src/experiments/run_ablation_unmixing.py --config configs/default.yaml
python src/experiments/run_ablation_fusion.py --config configs/default.yaml
```

---

## 20. Agent 实现优先级

Cursor Agent 请按以下顺序实现。

### Phase 1：数据读取与预处理

1. 创建项目目录。
2. 实现 `metadata.csv` 构建。
3. 实现图像读取与中心 ROI 裁剪。
4. 实现光谱 CSV 读取。
5. 实现光谱轴排序、范围裁剪 `[500,2500]`，默认不插值到固定长度。
6. 实现数据集类 `PairedInfraredSpectralDataset`。
7. 实现分层 train/val/test split。

### Phase 2：基础模型

1. 实现图像分支 `LightweightResNetEncoder`。
2. 实现光谱分支 `SpectralCNNEncoder`。
3. 实现 concat fusion。
4. 实现完整训练和验证流程。
5. 先跑通 `Image + Spectrum concat`。

### Phase 3：增强模块

1. 加入图像增强。
2. 加入光谱增强。
3. 实现 χ² / MI / PCA 波段选择。
4. 实现 NMF 解混。
5. 实现 gated fusion。
6. 实现 gated cross-attention fusion。

### Phase 4：对比实验

1. 实现传统机器学习 baselines。
2. 实现单模态 baselines。
3. 实现多模态融合 baselines。
4. 输出统一结果表格。

### Phase 5：消融实验

1. ROI 尺度消融。
2. 波段选择消融。
3. 解混消融。
4. 融合方式消融。
5. 数据增强消融。

### Phase 6：可解释性

1. 实现 forward hook feature map 可视化。
2. 实现 Grad-CAM / Grad-CAM++。
3. 实现 band importance 可视化。
4. 实现 NMF 端元与丰度可视化。
5. 控制输出样本数量。

---

## 21. 关键代码接口建议

### 21.1 Dataset 返回格式

```python
sample = {
    "image": image_tensor,          # [1, 64, 64]
    "spectrum": spectrum_tensor,    # [1, K] or [1, 1024]
    "abundance": abundance_tensor,  # [n_components], optional
    "label": label_tensor,
    "sample_id": sample_id,
    "image_path": image_path,
    "spectrum_path": spectrum_path,
}
```

### 21.2 Model forward

```python
def forward(self, image, spectrum, abundance=None):
    image_feat = self.image_encoder(image)
    spectral_feat = self.spectral_encoder(spectrum, abundance)
    fused_feat = self.fusion(image_feat, spectral_feat)
    logits = self.classifier(fused_feat)
    return logits
```

### 21.3 可解释性 forward

Grad-CAM 需要模型 forward 支持多输入：

```python
logits = model(image=image, spectrum=spectrum, abundance=abundance)
target_logit = logits[:, target_class].sum()
target_logit.backward()
```

---

## 22. 论文实验表格建议

### 22.1 主对比实验表

```text
Method                         Input             Acc     Macro-F1  Recall  AUC
SVM                            Spectrum          -       -         -       -
RF                             Spectrum          -       -         -       -
1D-CNN                         Spectrum          -       -         -       -
Spectral Transformer           Spectrum          -       -         -       -
Lightweight ResNet             ROI               -       -         -       -
Concat Fusion                  ROI+Spectrum      -       -         -       -
Gated Fusion                   ROI+Spectrum      -       -         -       -
FOV-SUFMNet                    ROI+Spectrum+NMF  -       -         -       -
```

### 22.2 ROI 消融表

```text
ROI Size    Acc     Macro-F1    Recall
48          -       -           -
58          -       -           -
64          -       -           -
72          -       -           -
```

### 22.3 波段选择消融表

```text
Band Method          K       Acc     Macro-F1
Full Spectrum        ~16000    -       -
PCA                  660     -       -
Chi-square           660     -       -
MI                   660     -       -
Attention            660     -       -
Chi-square+Attention 660     -       -
```

### 22.4 解混消融表

```text
Unmixing Setting                 Acc     Macro-F1
Without unmixing                 -       -
NMF abundance only               -       -
Selected spectrum + abundance    -       -
Full proposed                    -       -
```

---

## 23. 输出文件要求

训练结束后，至少输出：

```text
outputs/tables/main_results.csv
outputs/tables/ablation_roi.csv
outputs/tables/ablation_band.csv
outputs/tables/ablation_unmixing.csv
outputs/tables/ablation_fusion.csv

outputs/figures/confusion_matrix/main_confusion_matrix.png
outputs/figures/gradcam/*.png
outputs/figures/feature_maps/*.png
outputs/figures/band_importance/*.png
outputs/figures/spectra/*.png
```

---

## 24. 实现注意事项

1. 不要把类别写死为两个，使用配置中的 `num_classes`。
2. 不要把 `[500,2500]` 写成波长 nm，用户已确认是波数范围。
3. 不要使用目标检测流程，目标默认在中心 ROI。
4. 不要在全数据集上 fit scaler、band selector、PCA、NMF。
5. 不要对测试集做随机增强。
6. 不要让消融实验改变多个变量，每次只改一个模块。
7. 不要为了追求高准确率使用过强增强。
8. 小样本下模型不要过大，优先轻量模型。
9. 所有结果记录随机种子，并报告 mean ± std。
10. 可视化只对少量样本做，避免输出文件过大。
11. 禁止将文件名、目录名、文件路径、时间戳、样本编号、场景编号、采集顺序或由这些字段派生的特征输入模型、校准器、融合器或模型选择逻辑；这些字段只能用于数据审计、分组划分、追踪和可视化命名，严禁成为标签捷径。
12. `distance`、`angle` 等采集元数据只有在真实部署时能够可靠、实时、同口径获得，并经过审计证明不是类别采集流程、设备设置或场景安排的代理变量时才能作为模型输入；一旦使用，必须报告不使用元数据的消融结果。默认主模型禁止使用这些元数据。

---

## 25. README 中应说明的项目亮点

可写为：

```text
This project implements a field-of-view matched multimodal fusion framework for infrared ROI images and single-point infrared spectra. The infrared ROI is cropped from the image center according to the physical FOV correspondence between the infrared camera and the spectrometer. The spectral branch includes wavenumber alignment, band selection, and spectral unmixing to reduce background and atmospheric mixing effects. A lightweight image encoder and spectral encoder are fused through a gated cross-attention module for target recognition. The project also provides feature-map visualization, Grad-CAM/Grad-CAM++ explanation, spectral band importance analysis, and comprehensive ablation studies.
```

中文：

```text
本项目实现了一种基于视场匹配的红外局部图像与单点红外光谱融合识别框架。系统根据红外相机与光谱仪的视场对应关系，从红外图像中心裁剪与光谱仪瞬时视场一致的 ROI，并对单点光谱进行波数轴对齐、波段选择与光谱解混，以减弱背景和大气混合影响。模型采用轻量化图像分支和光谱分支提取多模态特征，并通过门控交叉注意力实现融合分类。同时，项目提供中间层特征图、Grad-CAM/Grad-CAM++、波段重要性和光谱解混结果等可解释性分析工具，以及完整的对比实验和消融实验流程。
```

---

## 26. 最小可运行版本 MVP

如果时间紧，先实现最小版本：

```text
1. metadata.csv
2. 中心 58×58 ROI 裁剪，resize 到 64×64
3. 光谱 [500,2500] 范围内保留原始长度，约 16000 个波段
4. Dataset
5. Image Encoder: small CNN
6. Spectrum Encoder: 1D-CNN
7. Fusion: concat
8. Classifier
9. train/eval
10. confusion matrix
```

然后再逐步加入：

```text
波段选择
NMF 解混
gated fusion
cross-attention
feature map
Grad-CAM
消融实验
```

---

## 27. 当前任务最终目标

最终项目应支持以下实验闭环：

```text
数据准备
→ 训练主模型
→ 训练对比模型
→ 跑消融实验
→ 输出指标表格
→ 输出混淆矩阵
→ 输出红外 ROI 特征图
→ 输出 Grad-CAM/Grad-CAM++
→ 输出光谱波段重要性
→ 输出光谱解混结果
→ 支撑 SCI 论文实验部分写作
```

---

## 28. 严格逐样本部署与评估约束（最高优先级）

本节是新增硬约束，优先级高于前文任何可能与之冲突的建议。主模型、论文主结果和最终测试必须模拟真实部署：每次可以只收到一个未知样本，不能假定同时拿到一批类别比例已知或稳定的数据。

### 28.1 禁止使用目标批类别比例先验

主实验和最终模型禁止使用任何类别比例先验知识，包括但不限于：

```text
训练集类别比例用于强制测试批预测数量
已知或假定测试批中 dove/uav 的数量
按类别配额进行 Top-K、排序或 Hungarian 分配
根据整批预测分布做分位数阈值、类别计数校正或 label-shift 校正
根据整批平均熵选择单模型、集成模型或分类阈值
利用目标批未标注样本共同拟合校准器、归一化器或测试时适应模块
```

不得因为当前数据集接近平衡，就假定真实部署批次也接近平衡。真实环境中可能连续出现同一类别，也可能出现极端类别不平衡。

训练集标签只能用于正常监督训练、训练集内预处理拟合和验证集模型选择，不能用于约束测试批最终预测类别数量。

### 28.2 单样本与批量推理必须等价

对任意测试样本 `x`，必须满足：

```python
predict_one(x) == predict_batch([..., x, ...])[x]
```

具体要求：

- 同一样本单独输入、与其他样本组成小批输入、整批输入时，预测类别必须完全一致。
- 预测类别必须完全一致。概率或 logits 只允许存在浮点并行计算造成的极小误差：CPU 建议最大绝对误差 `<= 1e-5`，CUDA 因不同 batch shape 可能选择不同并行计算核，默认验收上限为 `<= 1e-3`；任何超过阈值或导致类别变化的情况都必须排查。
- 预测不得依赖 batch size、批中其他样本、批内类别组成或样本顺序。
- 必须在 `model.eval()` 下推理；BatchNorm 只能使用训练阶段冻结的 running statistics，不能在测试批上更新。
- 禁止在测试批内进行 batch statistics normalization、跨样本 attention、批级原型更新或批级阈值选择。
- 如果使用 TTA、MC Dropout 或模型集成，每个样本的规则必须预先固定且独立执行，不能读取同批其他样本的信息。

必须新增自动化一致性测试，至少检查：

```text
batch_size = 1 / 2 / 16 / full batch
原始顺序 / 随机打乱顺序
同一样本搭配不同 companion samples
单样本概率与批量概率误差
单样本标签与批量标签一致性
```

### 28.3 禁止测试集驱动的模型选择

- 所有网络结构、超参数、融合权重、阈值、checkpoint、随机种子和集成权重只能由训练集和验证集确定。
- 禁止比较多个方法的测试集结果后，再选择测试准确率最高的方法作为最终模型。
- 禁止根据测试集 AUC、预测类别数、平均熵、错误样本或混淆矩阵反向修改最终规则，然后仍把同一测试集称为无偏测试集。
- 测试集在方案冻结后原则上只评估一次；如果测试集已经参与多轮开发，必须明确标记为 development test，并增加从未参与开发的外部测试集，或使用严格 nested cross-validation。
- 决策阈值必须在训练/验证数据上固定。多类别主模型默认使用固定 `argmax`，不能在测试批上重新定阈值。

### 28.4 推理输入必须与真实部署一致

主模型只能使用真实部署时稳定可获得的信息：

```text
当前样本的红外图像
与该图像同步采集的当前样本光谱
由训练集拟合并固定的预处理器
```

以下信息默认禁止作为分类特征：

```text
文件名中的类别字符串
class_dir / image_path / spectrum_path
timestamp / scene_id / sample_id
由采集顺序、目录结构或人工整理规则泄露的标签信息
```

`distance`、`angle` 等采集条件只有在真实部署传感器能够可靠实时提供、且不会成为类别采集流程的代理变量时才允许进入模型；使用时必须同时报告“不使用该元数据”的消融结果。默认主模型不使用这些元数据。

### 28.5 当前 SPCEC 类结果的处理

任何使用源类别比例约束、整批预测熵选择或类别配额分配的方法，都不满足本节要求：

- 不能作为主模型。
- 不能写入论文主结果表。
- 不能用于宣称测试准确率达到 95%。
- 如需保留，只能作为明确标注为“违反逐样本部署假设的历史诊断实验”，并与正式结果隔离。

正式主结果必须来自逐样本独立预测；单样本推理与整批推理应得到相同结果。

---

## 29. 面向真实应用建议增加的约束

除第 28 节硬约束外，建议将以下内容纳入论文和工程验收。

### 29.1 防止采集会话与近重复泄漏

- 除分层随机划分外，必须增加按 `scene_id`、采集日期、采集会话或时间簇分组的 Group Split。
- 同一短时间段、同一目标轨迹、同一背景和高度相似样本不得跨 train/val/test。
- 如果无法确认样本是否近重复，应使用图像感知哈希、光谱相似度和时间间隔进行审计。
- 论文主结论优先采用 group-aware split；随机 split 作为补充上限结果。

### 29.2 图像—光谱配对质量

- 图像与光谱必须来自同一目标、同一时刻或明确容许的同步误差范围。
- 最近时间戳配对必须保存时间差并做 exact-only / nearest-pair 消融。
- 不得因为配对规则与类别采集流程相关而引入标签捷径。
- 对严重不同步、文件缺失或光谱范围异常的样本应拒绝推理或输出质量告警。

### 29.3 域偏移与外部验证

至少评估以下变化：

```text
不同日期和背景
不同距离与角度
不同天气、温度和大气条件
不同设备或重新标定后的设备
不同目标个体、无人机型号和鸟类种类
```

投稿前应增加完全未参与开发的外部测试集。只有随机划分上的高准确率不足以证明真实泛化能力。

### 29.4 开集与未知目标

真实环境不只包含鸽子和当前无人机型号。模型需要考虑：

- 其他鸟类、其他无人机、飞机、昆虫、云层和背景热源。
- 未知类别检测或拒识机制，而不是强制归入已知类别。
- 报告 OOD AUROC、FPR95 或拒识率；新增类别后继续使用统一多类别接口。

### 29.5 缺失模态与质量控制

- 图像正常但光谱无效、光谱正常但图像损坏时，模型应能检测质量问题。
- 评估 image-only / spectrum-only fallback，不允许用全零张量冒充有效模态而不告警。
- 输出每个样本的质量标志、置信度和可选 abstain 状态。

### 29.6 与实际风险匹配的指标

除 Accuracy、Macro-F1、AUC 外，建议报告：

```text
每类 Recall / Precision
无人机漏报率与鸟类误报率
Specificity / FPR / FNR
PR-AUC
ECE / Brier Score / NLL 概率校准指标
95% bootstrap confidence interval
```

任何校准器只能在训练集或验证集上拟合，并在部署时逐样本固定应用。

### 29.7 资源与可复现性

- 同时报告单样本 batch=1 的 Params、FLOPs、显存、端到端延迟和吞吐率。
- 论文主模型应给出单模型结果；如使用集成，必须单独报告模型数量和总开销。
- 保存配置、随机种子、数据划分、数据文件哈希、环境版本和 checkpoint 哈希。
- 在允许的数值误差范围内，重复运行应得到一致结果。
