<div align="center">

<h1><b>CSTLF: From Asymmetric Bi-Temporal Encoding to Semantic Transition Mapping<br>in High-Resolution Remote Sensing under Weak Supervision</b></h1>

<p>
  <a href="https://github.com/BoazGithub/CSTLF_V1">
    <img src="https://img.shields.io/badge/Code-GitHub-blue?logo=github" alt="GitHub"/>
  </a>
  <a href="#">
    <img src="https://img.shields.io/badge/Status-Under%20Review-orange" alt="Status"/>
  </a>
  <a href="#">
    <img src="https://img.shields.io/badge/License-Non--Commercial%20Research-lightgrey" alt="License"/>
  </a>
</p>

</div>

---

<h2 align="left">Authors</h2>

**Boaz Mwubahimana**<sup>1</sup>,
Dingruibo Miao<sup>1*</sup>,
Yan Jianguo<sup>1*</sup>,
Le Ma<sup>1</sup>,
Clarisse Kagoyire<sup>2</sup>,
Ange Felix Nsanziyera<sup>3</sup>,
Swalpa Kumar Roy<sup>4</sup>,
Yumin Tan<sup>5</sup>,
Ruisheng Wang<sup>6</sup>,
Xiao Huang<sup>7</sup>

<sup>1</sup> LIESMARS, Wuhan University &nbsp;|&nbsp;
<sup>2</sup> CGIS, University of Rwanda &nbsp;|&nbsp;
<sup>3</sup> INES Ruhengeri &nbsp;|&nbsp;
<sup>4</sup> Tezpur University &nbsp;|&nbsp;
<sup>5</sup> Beihang University &nbsp;|&nbsp;
<sup>6</sup> Shenzhen University &nbsp;|&nbsp;
<sup>7</sup> Emory University

<sup>*</sup> Corresponding authors:
[miaodrb@whu.edu.cn](mailto:miaodrb@whu.edu.cn) &nbsp;|&nbsp;
[jgyan@whu.edu.cn](mailto:jgyan@whu.edu.cn)

---

## Updates

| | |
|---|---|
| :zap: | April 2026: CSTLF manuscript submitted for peer review at ISPRS Journal of Photogrammetry and Remote Sensing. |
| :zap: | April 2026: sKwandaSCD\_V1 dataset and codebase are available; pretrained weights will be released after review. |

---

## Overview

This study introduces the **Cross-Spatio-Temporal Learning Framework (CSTLF)**, a unified architecture for semantic land-cover change detection. To address the limitations of symmetric bi-temporal encoders and dense annotation bottlenecks, CSTLF combines **CNN-based spatial feature extraction**, **LSTM-based sequential state propagation**, and **Transformer-driven global attention** within a single end-to-end network. Weakly supervised pseudo-labels derived from low-resolution global land-cover (GLC) products guide training, so the model produces semantic transition maps without dense pixel-level annotations.

CSTLF and the **sKwandaSCD\_V1** dataset can be accessed [[here](https://github.com/BoazGithub/CSTLF_V1)].

---

## Graphical Abstract

> Graphical abstract illustrating the synergistic multi-scale and multi-temporal
> feature extraction within the CSTLF architecture. It highlights the integration
> of CNN, LSTM, and Transformer branches to resolve spatial heterogeneity and
> temporal dependencies in high-resolution remote sensing imagery.
<img width="863" height="259" alt="image" src="https://github.com/user-attachments/assets/c0f0019b-2f4d-422a-8482-7a1f96d09415" />

---

## Requirements

Dependencies are listed in `requirement.txt`:

```bash
pip install -r requirement.txt
```

The training and evaluation code in this repository imports `torch`, `numpy`, `PyYAML`, and `tqdm` directly. The other entries in `requirement.txt` (for example `opencv-python`, `timm`, `einops`, `scipy`, `scikit-learn`, `Pillow`, `tensorboard`) are not imported by the files in the current snapshot. They are presumably needed by the dataset loader, which is not yet included (see [Status](#status-of-the-code)). Please confirm before trimming the file.

A CUDA-capable GPU is recommended. The code falls back to CPU when CUDA is not available, but training is impractically slow on CPU.

---

## Repository Layout

```
CSTLF_V1/
├── main.py                  # Trainer, evaluator and command-line entry point
├── train.sh                 # Convenience launcher: bash train.sh [DATASET]
├── requirement.txt          # Python dependencies
├── configs/                 # One YAML file per dataset (see Configuration)
│   ├── sKwandaSCD_V1.yaml
│   ├── SECOND.yaml
│   └── LsSCD_Ex.yaml
├── datasets/
│   └── scd_dataset.py       # build_dataset(...)  (not yet included)
├── models/
│   ├── __init__.py
│   ├── cstlf.py             # MSFFN, DbTSAM, CTFN, WSPLR, Decoder, CSTLF
│   └── losses.py            # CSTLFLoss (L_sup, L_psu, L_temp, L_cons)
└── utils/
    ├── __init__.py
    └── metrics.py           # SCDMetrics: mIoU, OA, macro F1, SeK
```

---

## Usage

**Train on sKwandaSCD\_V1** (either form works):

```bash
python main.py --config configs/sKwandaSCD_V1.yaml --mode train
bash train.sh sKwandaSCD_V1
```

**Resume training from a checkpoint:**

```bash
python main.py --config configs/sKwandaSCD_V1.yaml --mode train \
               --resume checkpoints/sKwandaSCD_V1/latest.pth
```

**Evaluate a checkpoint on the test split:**

```bash
python main.py --config configs/SECOND.yaml --mode eval \
               --checkpoint checkpoints/SECOND/best.pth
```

Training writes `best.pth` (highest validation mIoU), `final.pth`, and optional `epoch_XXX.pth` snapshots to `output.save_dir`.

> **Note:** the `main.py` docstring mentions `--mode infer` for large-scale GeoTIFF inference. This mode is not implemented in the current code. The parser accepts only `train` and `eval`.

---

## Configuration

Each run is driven by a YAML file. The keys read by the current code are:

```yaml
dataset:
  name: sKwandaSCD_V1          # passed to build_dataset()
  root: data/sKwandaSCD_V1     # dataset root directory
  img_size: [512, 512]
  augment: true                # used for the training split only

model:                         # passed to CSTLF(...)
  in_ch: 3
  base_ch: 64
  num_classes: 9               # 8 change categories + background
  num_heads: 4
  patch_size: 8
  tau_init: 0.75
  tau_min: 0.45

loss:
  lambda_sup: 1.0
  lambda_psu: 0.6
  lambda_temp: 0.3
  lambda_cons: 0.15
  ignore_index: -1

training:
  batch_size: 8
  num_workers: 4
  epochs: 100
  lr: 1.0e-4
  weight_decay: 1.0e-2
  warmup_epochs: 0             # read for the scheduler length only; no warm-up is applied

output:
  save_dir: checkpoints/sKwandaSCD_V1
  save_freq: 10                # save an epoch_XXX.pth every N epochs
```

The loss weights, WS-PLR thresholds, and model sizes above match the defaults in `models/losses.py` and `models/cstlf.py`. The training hyperparameters (batch size, workers, learning rate, weight decay, epochs, save frequency) and the dataset paths are example values only. They are not the settings used for the published results. The YAML files in `configs/` are not included in the current snapshot, so use this as a template.

### Dataset contract

`build_dataset(name, root, split, img_size, augment)` must return a PyTorch dataset whose samples are dictionaries with these keys:

| Key | Shape | Meaning |
|---|---|---|
| `T1` | `(C, H, W)` | Pre-change image |
| `T2` | `(C, H, W)` | Post-change image |
| `label_to` | `(H, W)` | Semantic label map for T2 (`ignore_index` for void or unlabeled pixels) |

Splits used by the code are `train`, `val` and `test`.

---

## Architecture

The CSTLF architecture integrates four core components:

- **Multi-Scale Feature Fusion Network (MSFFN)**: three parallel branches at full, 1/2 and 1/4 resolution, fused with softmax scale weights computed from the full-resolution branch.
- **Dual-branch Temporal–Spatial Attention Mechanism (DbTSAM)**: self-attention over patch tokens for each date (intra-temporal), and a sigmoid gate between the two dates' global descriptors (inter-temporal). The two branches are combined multiplicatively.
- **Cross-Temporal Fusion Network (CTFN)**: an LSTM over the two date descriptors and a two-layer Transformer encoder, combined by a learned sigmoid gate, with a residual connection to the input features.
- **Weakly Supervised Pseudo-Label Refinement (WS-PLR)**: accepts a predicted label when the confidence (maximum class probability minus normalised entropy) exceeds a threshold. The threshold decays from `tau_init` toward `tau_min` over training. Its purpose is to reduce the effect of noisy GLC supervision.

A decoder upsamples the fused features to full resolution. The model returns logits, class probabilities, the argmax map, the per-pixel confidence, and the refined pseudo-labels.

### Algorithm Flow

```
HR Multi-Temporal Input (T1, T2)
         │
         ▼
   ┌───────────┐
   │   MSFFN   │  Fine / Medium / Coarse branches → Scale-weighted fusion
   └─────┬─────┘
         │
         ▼
   ┌───────────┐
   │  DbTSAM   │  Spatial branch ⊗ Temporal branch → Joint attention
   └─────┬─────┘
         │
         ▼
   ┌───────────┐
   │   CTFN    │  LSTM + Transformer → Adaptive gating → Residual fusion
   └─────┬─────┘
         │
         ▼
   Decoder → Semantic change logits
         │
         ▼
   ┌───────────┐
   │  WS-PLR   │  Confidence filtering → Pseudo-label refinement
   └─────┬─────┘
         │
         ▼
   Semantic change map + per-pixel confidence map
```

### Network Workflow Figures

Figure files are referenced by the manuscript. The names below are the versions currently available:

- `cstlf_frameworkv99.pdf`: overall tri-branch architecture
- `Fig_MSFFN.pdf`: multi-scale feature fusion design
- `Fig_DbTSAM.pdf`: DbTSAM attention design
- `Fig_CTFN.pdf`: CTFN design
- `Fig_WSPLR.pdf`: WS-PLR refinement

---

## Loss Function

The total loss is

L_total = λ₁·L_sup + λ₂·L_psu + λ₃·L_temp + λ₄·L_cons

- **L_sup**: class-weighted cross-entropy on labeled pixels.
- **L_psu**: confidence-weighted cross-entropy on pseudo-labeled pixels.
- **L_temp**: MSE between fused temporal features. **Currently inactive**: the trainer passes zero placeholder tensors, so this term is always zero.
- **L_cons**: KL divergence between pooled multi-scale features. **Currently inactive** for the same reason.

See [Status](#status-of-the-code).

---

## Results

### Tracking Training Progress

Convergence is monitored across **mIoU**, **OA**, **SeK**, and **F1-score**. The tri-branch fusion is intended to give a stable loss decline while improving semantic change detection for both urban and agricultural classes.

### Feature Pattern Recognition

Visualization of the feature flow, showing how MSFFN and DbTSAM capture multi-scale global and local dependencies across heterogeneous land-cover distributions.

---

## Quantitative Results

### Main Comparison (mIoU / OA / SeK)

| Method | sKwandaSCD\_V1 mIoU↑ | OA↑ | SeK↑ | SECOND mIoU↑ | OA↑ | SeK↑ | LsSCD-Ex mIoU↑ | OA↑ | SeK↑ |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| ClearSCD | 67.3 | 84.2 | 14.1 | 63.8 | 82.1 | 11.8 | 69.1 | 84.7 | 15.2 |
| HRSCD-S1 | 69.7 | 85.8 | 16.3 | 66.2 | 83.7 | 13.7 | 71.2 | 86.3 | 17.4 |
| HRSCD-S2 | 68.9 | 85.1 | 15.8 | 65.4 | 83.2 | 13.2 | 70.8 | 85.9 | 16.9 |
| ChangeMamba | 72.4 | 87.3 | 19.6 | 69.5 | 85.4 | 17.1 | 74.8 | 88.7 | 21.3 |
| ChangeMask | 74.1 | 88.2 | 21.4 | 71.3 | 86.8 | 18.9 | 76.3 | 89.4 | 23.1 |
| SSCD-1 | 75.8 | 89.1 | 23.2 | 73.0 | 87.5 | 20.5 | 78.1 | 90.2 | 25.0 |
| BiSRNet | 76.5 | 89.7 | 24.1 | 74.2 | 88.1 | 21.3 | 79.0 | 90.8 | 25.8 |
| SCanNet | <u>77.2</u> | <u>90.1</u> | <u>25.0</u> | <u>75.1</u> | <u>88.6</u> | <u>22.1</u> | <u>79.7</u> | <u>91.1</u> | <u>26.6</u> |
| **CSTLF (Ours)** | **84.8** | **93.4** | **30.1** | **81.9** | **92.3** | **27.2** | **84.9** | **93.6** | **31.7** |

*Bold: best. Underline: strongest baseline.*
*SeK: Separated Kappa (Yang et al., IEEE TGRS 2023), which separates non-change dominance from semantic change scoring.*

---

## Qualitative Results

### State-of-the-Art Comparison

Qualitative comparisons of CSTLF against all eight comparison methods are provided across all three benchmarks, including:

- Semantic change maps and changed-pixel binary masks
- Probability threshold and confidence maps from WS-PLR inference
- Large-scale predictions over Kigali (Kimihurura and Kanombe districts, 0.5 m)
- Few-shot predictions under noisy pseudo-labels from GLC products (ESA, ESRI, NLA)

### Comparison Methods (Paper Baselines)

| Method | Reference |
|:---|:---|
| ClearSCD | [Béchaz et al., ISPRS P&RS 2026](https://doi.org/10.1016/j.isprsjprs.2025.11.024) |
| HRSCD-S1 / HRSCD-S2 | [Daudt et al., CVIU 2019](https://doi.org/10.1016/j.cviu.2019.07.003) |
| ChangeMamba | [Chen et al., IEEE TGRS 2024](https://doi.org/10.1109/TGRS.2024.3417253) |
| ChangeMask | [Zheng et al., ISPRS JPRS 2022](https://doi.org/10.1016/j.isprsjprs.2021.10.015) |
| SSCD-1 | [Zheng et al., IGARSS 2021](https://doi.org/10.1109/IGARSS47720.2021.9553768) |
| BiSRNet | [Ding et al., IEEE TGRS 2022](https://doi.org/10.1109/TGRS.2022.3154390) |
| SCanNet | [Ding et al., arXiv 2022](https://arxiv.org/abs/2212.05245) |

---

## Dataset Preparation

### sKwandaSCD\_V1 Dataset Overview

The **sKwandaSCD\_V1** dataset consists of **512 × 512** pixel bi-temporal patches at **1.07 m** ground sampling distance, acquired from Google Earth quarterly between 2020 and 2024 over three major metropolitan areas in Rwanda (Kigali, Nyagatare, Bugesera). It provides **8 semantic change categories**: built-up, road/impervious, bare land, low vegetation, water, farmland, forest, and wetlands. Weak supervision is derived from aggregated GLC products (ESA, ESRI, NLA).

### Dataset Structure

```
data/
├── sKwandaSCD_V1/
│   ├── train/
│   │   ├── T1/      # Pre-change imagery (512×512 patches)
│   │   ├── T2/      # Post-change imagery (512×512 patches)
│   │   └── label/   # Weakly supervised pseudo-labels
│   ├── val/
│   └── test/
├── SECOND/
│   └── [official structure; see Yang et al. 2023]
└── LsSCD_Ex/
    └── [official structure; see Tang et al. 2026]
```

### Benchmark Datasets

| Dataset | Source | Download |
|:---|:---|:---|
| sKwandaSCD\_V1 | This work | [[Request access]](https://github.com/BoazGithub/CSTLF_V1) |
| SECOND | Yang et al., IEEE TGRS 2023 | [[Official]](https://captain-whu.github.io/SCD/) |
| LsSCD-Ex | Tang et al., JAG 2026 | [[DreamCD repo]](https://github.com/tangkai-RS/DreamCD) |

---

## Status of the Code

| Component | Status |
|---|---|
| MSFFN, DbTSAM, CTFN, decoder, WS-PLR forward pass | Implemented |
| Training loop, validation, checkpointing, resume | Implemented |
| Test-set evaluation (`--mode eval`) | Implemented |
| Supervised and pseudo-label losses (L_sup, L_psu) | Implemented |
| Temporal and consistency losses (L_temp, L_cons) | **Not active.** The trainer passes zero placeholder features, so both terms are zero. |
| Iterative pseudo-label update across training steps | **Not active.** Pseudo-labels are reset to −1 for each batch, so refinement happens within a single forward pass only. |
| Large-scale GeoTIFF inference (`--mode infer`) | **Not implemented.** Mentioned in `main.py` documentation only. |
| `datasets/scd_dataset.py` (`build_dataset`) | Not included in this snapshot. |
| Files in `configs/` | Not included in this snapshot. Use the template in [Configuration](#configuration). |
| Learning-rate warm-up | Not implemented. `warmup_epochs` only shortens the cosine schedule length. |
| Pretrained weights | To be released after review. |

---

## Citation

If you use CSTLF or the sKwandaSCD\_V1 dataset in your research, please cite:

```bibtex
@article{mwubahimana2026cstlf,
  author  = {Mwubahimana, Boaz and Miao, Dingruibo and Jianguo, Yan
             and Ma, Le and Kagoyire, Clarisse and Nsanziyera, {Ange Felix}
             and Roy, {Swalpa Kumar} and Tan, Yumin
             and Wang, Ruisheng and Huang, Xiao},
  title   = {CSTLF: From Asymmetric Bi-Temporal Encoding to Semantic
             Transition Mapping in High-Resolution Remote Sensing
             under Weak Supervision},
  journal = {Under Review},
  year    = {2026}
}
```

*This entry will be updated with full journal and DOI details upon acceptance.*

---

## Contact

For questions, dataset access requests, or collaboration enquiries, please reach out to **Boaz Mwubahimana** at [aiboaz1896@gmail.com](mailto:aiboaz1896@gmail.com) or open an issue in this repository.

---

## License

The code and datasets are released for **non-commercial and research purposes only**. For commercial applications, please contact the corresponding authors.

---

## Acknowledgement

This work was supported by the **Planetary Science Research Group** at the State Key Laboratory of Information Engineering in Surveying, Mapping and Remote Sensing (LIESMARS), **Wuhan University**. The authors thank the National Land Authority of Rwanda (NLA), ESA, and USGS for providing satellite imagery and reference datasets, and the providers of the SECOND and LsSCD-Ex benchmarks for enabling rigorous comparative evaluation.
