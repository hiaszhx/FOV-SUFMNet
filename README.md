# FOV-SUFMNet

**Field-of-View Matched Spectral Unmixing Fusion Network** (视场匹配光谱解混融合网络)

A field-of-view matched multimodal fusion framework for infrared ROI images and
single-point infrared spectra. The infrared ROI is cropped from the image center
according to the physical FOV correspondence between the infrared camera and the
spectrometer. The spectral branch performs wavenumber alignment, band selection,
and spectral unmixing to reduce background and atmospheric mixing effects. A
lightweight image encoder and a spectral encoder are fused through a gated
cross-attention module for target recognition (pigeon vs. UAV, extensible to more
classes).

## Data layout

Each sample is an image + spectrum pair sharing the same filename stem in the
same folder:

```
data/<class_dir>/<date>/<stem>.png    # 640x512 grayscale infrared frame
data/<class_dir>/<date>/<stem>.csv    # single-point spectrum (SampleWave,SampleDN)
```

`class_dir` maps to a class label via `configs/default.yaml` `data.class_dir_map`
(`dove -> dove`, `ph4p -> uav`). Only samples with both files are used.

The spectrum `SampleWave` axis is treated as **wavenumber (cm^-1)** and cropped to
`[500, 2500]` (~16000 native bands; no resampling to 1024).

## Environment

Python 3.12 with the project virtual environment at `E:\VScode_Python\.venv`
(PyTorch CUDA build, scikit-learn, scipy, pandas, matplotlib, opencv, pillow).
See `requirements.txt`.

## Quick start

```bash
# 1. Build metadata.csv (pairs images + spectra, parses labels)
python scripts/prepare_data.py --config configs/default.yaml

# 2. Train the main model (multi-seed, reports mean +/- std).
#    Interpretability figures (feature maps / Grad-CAM / spectral plots) are
#    generated automatically during training. Add --no-visualize to skip them.
python scripts/train_main.py --config configs/default.yaml

# 3. (Optional) Persist a checkpoint for standalone eval/visualize later
python scripts/train_main.py --config configs/default.yaml --save-checkpoints
python scripts/eval_main.py --config configs/default.yaml \
    --checkpoint outputs/checkpoints/best_macro_f1.pth
```

Deployable paper main-result workflow (all commands use the required venv):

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

The paper main result must be strictly sample-independent: the same sample must
receive the same probability and class when evaluated alone, in a small batch,
or in the full test set. Class-ratio constraints, target-batch entropy model
selection, batch quantiles, and transductive calibration are forbidden.

The valid paper candidate is **Style-CrossFit FOV-SUFMNet**: one standard model,
one training-only MixStyle model, and five cross-fit experts. Their probabilities
are fused using the same fixed one-third weights for every sample. Checkpoint-level
evaluation gives **95.04% +/- 1.23% Accuracy**, **95.01% +/- 1.25% Macro-F1**, and
**99.40% +/- 0.64% AUC** over seeds 42/43/44. It uses seven models and 10,461,899
total parameters, so the paper must disclose this cost and retain the single-model
94.33% +/- 4.43% result as the efficiency baseline.

The earlier SPCEC result is retained only as invalidated experiment history. It
cannot be used as the paper main result because it changes predictions according
to target-batch composition.

File names, directories, timestamps, scene/sample identifiers, collection order,
and derived fields are audit-only and never enter prediction. Distance/angle
metadata are also excluded by default; they may only be studied when reliably
available at deployment and audited not to proxy the class, with a no-metadata
ablation reported.

> Visualizations run during training on the in-memory model (see
> `visualization.run_during_train`), independent of checkpoint saving.
> Checkpoint saving is controlled by `output.save_checkpoints` (default `false`);
> the standalone `eval_main.py` / `visualize_main.py` scripts require those
> artifacts, so train with `--save-checkpoints` before running them.

Outputs are written under `outputs/`:

```
outputs/metadata.csv
outputs/checkpoints/{best_macro_f1.pth,last.pth}
outputs/cache/{pipeline_seed*.joblib, split_*_seed*.csv}
outputs/tables/{main_results.csv, main_results_single.csv,
                style_crossfit_checkpoint_results.csv}
outputs/figures/confusion_matrix/main_confusion_matrix.png
```

## Architecture

```
image 640x512 -> center ROI 58x58 -> resize 64x64 -> LightweightResNet+CBAM -> F_img(256)
spectrum CSV  -> crop [500,2500] -> SG smooth -> SNV/minmax
              -> chi2 Top-K(660) band selection (+ learnable band attention)
              -> 1D-CNN + Transformer -> F_spec(256)
              -> NMF abundance (n=3) -> MLP -> concat into F_spec
F_img + F_spec -> Gated Cross-Attention Fusion -> Classifier -> class logits
```

Loss is `CrossEntropyLoss` (supports `num_classes >= 2`, never hardcoded to binary).

## No-leakage guarantee

Data is split first; scaler / chi2 / MI / PCA / NMF are fit on the **training
split only** and then applied to val/test (`src/features/pipeline.py`).

Inference must not use target-batch statistics or target class proportions.
Calibration and thresholds must be fixed using train/validation data and then
applied independently to each sample.

## Project structure

```
src/
  config.py                 # YAML config loader
  utils/                    # seed, logging, paths/device
  data/                     # metadata, image/spectrum IO, preprocessing, dataset, split
  features/                 # band selection, NMF unmixing, fit-on-train pipeline
  models/                   # image/spectral encoders, fusion, classifier, FOV-SUFMNet
  train/                    # datamodule, trainer, metrics
  interpret/                # feature maps, Grad-CAM++, spectral viz (later phase)
  experiments/              # ablation runners (later phase)
scripts/                    # prepare_data, train_main, eval_main, visualize_main
configs/default.yaml
```

## Comparison, ablations & cross-validation

> Full run instructions, code entry points, and output mapping are documented in
> [EXPERIMENTS.md](EXPERIMENTS.md).

One-click: run the whole suite and consolidate all result tables into
`outputs/tables/SUMMARY.md`:

```bash
python scripts/run_all.py --config configs/default.yaml          # full suite
python scripts/run_all.py --num-seeds 1                          # quick smoke run
python scripts/run_all.py --with-cv                              # also 5-fold CV
python scripts/run_all.py --summary-only                         # rebuild summary only
```

```bash
# Classical + deep baselines (sklearn SVM/RF/KNN/PCA+SVM/chi2+SVM/NMF+SVM,
# MLP / 1D-CNN / Spectral Transformer / ResNet / ResNet18 / fusion variants)
python scripts/run_baselines.py --config configs/default.yaml   # -> outputs/tables/baselines.csv

# 5-fold stratified cross-validation (supplementary)
python scripts/run_cv.py --config configs/default.yaml          # -> outputs/tables/cv_results.csv

# Ablations (one factor each)
python -m src.experiments.run_ablation_roi       --config configs/default.yaml
python -m src.experiments.run_ablation_band      --config configs/default.yaml
python -m src.experiments.run_ablation_unmixing  --config configs/default.yaml
python -m src.experiments.run_ablation_fusion    --config configs/default.yaml
python -m src.experiments.run_ablation_modality  --config configs/default.yaml
python -m src.experiments.run_ablation_augment   --config configs/default.yaml
```

Efficiency metrics (parameters / FLOPs / inference latency) for the main model
are written to `outputs/tables/efficiency.csv` during training, and a `params`
column is reported per deep baseline in `baselines.csv`.

## Implemented features

- Train-time image + spectrum augmentation (train-only).
- Baselines: sklearn (SVM/RF/KNN/PCA+SVM/chi2+SVM/NMF+SVM) + single-modal DL
  (MLP, 1D-CNN, Spectral Transformer, ResNet, ResNet18) + fusion variants.
- Ablations: ROI size, band method/K, unmixing, fusion, modality, augmentation.
- Cross-validation: 5-fold stratified (`run_cv.py`).
- Batch-invariance verification for single-sample deployment
  (`scripts/check_batch_invariance.py`).
- Efficiency: params / FLOPs (thop) / inference latency.
- Interpretability: feature-map hooks, Grad-CAM/Grad-CAM++, band importance,
  learned band-attention weights, NMF endmember/abundance plots.
