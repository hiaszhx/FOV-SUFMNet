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

# 2. Train the main model (multi-seed, reports mean +/- std)
#    Checkpoints are NOT saved by default; add --save-checkpoints (or set
#    output.save_checkpoints: true) to persist artifacts for eval/visualize.
python scripts/train_main.py --config configs/default.yaml --save-checkpoints

# 3. Evaluate the saved checkpoint on its held-out test split
python scripts/eval_main.py --config configs/default.yaml \
    --checkpoint outputs/checkpoints/best_macro_f1.pth
```

> Checkpoint saving is controlled by `output.save_checkpoints` (default `false`).
> `eval_main.py` and `visualize_main.py` require these artifacts, so train with
> `--save-checkpoints` (or enable the config flag) before running them.

Outputs are written under `outputs/`:

```
outputs/metadata.csv
outputs/checkpoints/{best_macro_f1.pth,last.pth}
outputs/cache/{pipeline_seed*.joblib, split_*_seed*.csv}
outputs/tables/{main_results.csv, eval_main.csv}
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

## Roadmap (post-MVP)

- Train-time image + spectrum augmentation.
- Baselines: sklearn (SVM/RF/KNN/PCA+SVM/chi2+SVM/NMF+SVM), single-modal DL, fusion variants.
- Ablations: ROI size, band method/K, unmixing, fusion, modality, augmentation.
- Interpretability: feature-map hooks, Grad-CAM/Grad-CAM++, band importance, NMF endmember/abundance plots.
