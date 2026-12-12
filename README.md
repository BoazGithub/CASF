# 🌍 CASF

<h3 align="center">CASF: Cross-Asymmetric State-Space Framework for Temporal Structural Representation Learning Under Weak Supervision</h3>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.2+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch 2.2+">
  <img src="https://img.shields.io/badge/License-To%20be%20decided-lightgrey?style=for-the-badge" alt="License">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Status-Manuscript-blue?style=for-the-badge" alt="Status">
  <img src="https://img.shields.io/badge/IEEE%20TGRS-Submitted-blue?style=for-the-badge" alt="IEEE TGRS">
  <img src="https://img.shields.io/badge/sKwandaSCD__V1%20mIoU-84.8%25-orange?style=for-the-badge" alt="sKwandaSCD_V1 mIoU">
  <img src="https://img.shields.io/badge/LsSCD--Ex%20mIoU-84.9%25-red?style=for-the-badge" alt="LsSCD-Ex mIoU">
</p>

<p align="center">
  <a href="#-key-features">Key Features</a> •
  <a href="#-architecture">Architecture</a> •
  <a href="#-datasets">Datasets</a> •
  <a href="#-getting-started">Getting Started</a> •
  <a href="#-results">Results</a> •
  <a href="#-citation">Citation</a> •
  <a href="#-contact">Contact</a>
</p>

---

## 📢 Latest News

```diff
+ 📝 2026: Manuscript in IEEE TGRS format
+ 🧱 Repository restructured as an installable Python package
```

---

## 👥 Authors

<table>
<tr>
<td align="center"><strong>Authors</strong></td>
</tr>
<tr>
<td>

**Boaz Mwubahimana**¹ · Graduate Student Member, IEEE  
**Yan Jianguo**¹ ² · *Corresponding Author*  
**Dingruibo Miao**¹  
**Yumin Tan**³  
**Le Ma**¹ · Member, IEEE  
**Swalpa Kumar Roy**⁴ · Senior Member, IEEE  
**Ange Felix Nsanziyera**⁵  
**Remy Dukundane**⁶  
**Xiao Huang**⁷  
**Ruisheng Wang**⁸ · Senior Member, IEEE

</td>
</tr>
</table>

### 🏛️ Affiliations

1. **State Key Laboratory of Information Engineering in Surveying, Mapping and Remote Sensing (LIESMARS)**, Wuhan University, Wuhan, China
2. **Xinjiang Astronomical Observatory**, Chinese Academy of Sciences, Urumqi, China
3. **Hangzhou International Innovation Institute**, Beihang University, Hangzhou, China
4. **Department of Computer Science and Engineering**, Tezpur University, Assam, India
5. **Institute of Applied Sciences Ines Ruhengeri**, Ruhengeri, Rwanda
6. **College of Engineering**, Carnegie Mellon University Africa, Kigali, Rwanda
7. **Department of Environmental Sciences**, Emory University, Atlanta, USA
8. **School of Architecture and Urban Planning**, Shenzhen University, Shenzhen, China

📧 **Corresponding Author**: Yan Jianguo ([jgyan@whu.edu.cn](mailto:jgyan@whu.edu.cn))

---

## 📖 Abstract

<div align="center">
<img src="https://img.shields.io/badge/Problem-Symmetric%20Encoding-red?style=flat-square" alt="Problem">
<img src="https://img.shields.io/badge/Solution-Asymmetric%20State--Space%20Fusion-green?style=flat-square" alt="Solution">
<img src="https://img.shields.io/badge/Application-Semantic%20Change%20Detection-blue?style=flat-square" alt="Application">
</div>

<br>

Semantic change detection (SCD) from high-resolution imagery needs both the occurrence and the semantic direction of each land-cover transition. Many existing Siamese-based methods use shared or structurally symmetric feature pathways for the two epochs. **CASF** instead processes the two epochs asymmetrically: each epoch has its own CNN multi-scale stream and epoch-specific spatial attention, and a **bidirectional VisionMamba-style selective scan** fuses the two epochs with the CNN features. A weakly supervised pseudo-label refinement (WS-PLR) schedule combines confidence thresholds with a normalised-entropy filter to reduce the influence of noisy pseudo-labels. On sKwandaSCD_V1, SECOND and LsSCD-Ex, the manuscript reports gains of up to 8.3 points in mIoU and 5.1 points in SeK over the evaluated methods.

<p align="center">
  <img src="docs/figures/graphical_abstract_breakingSymmetric_toAsymmetricV99.png" alt="Graphical abstract: symmetric versus cross-asymmetric SCD" width="90%">
</p>

### 🔑 Key Innovation

- **Cross-Asymmetric Encoding**: separate CNN streams and epoch-specific spatial attention for the two acquisition dates
- **State-Space Fusion**: a bidirectional VisionMamba-style selective scan over the two epochs, fused with CNN branches
- **Weakly Supervised Refinement**: confidence-scheduled pseudo-labels with a normalised-entropy gate

---

## 🎯 Key Features

<table>
<tr>
<td width="33%" align="center">
<img src="https://img.shields.io/badge/mIoU-84.8%25-success?style=for-the-badge" alt="mIoU"><br>
<strong>sKwandaSCD_V1</strong><br>
<sub>OA 93.4% · SeK 30.1</sub>
</td>
<td width="33%" align="center">
<img src="https://img.shields.io/badge/mIoU-81.9%25-important?style=for-the-badge" alt="mIoU"><br>
<strong>SECOND</strong><br>
<sub>OA 92.3% · SeK 27.2</sub>
</td>
<td width="33%" align="center">
<img src="https://img.shields.io/badge/mIoU-84.9%25-informational?style=for-the-badge" alt="mIoU"><br>
<strong>LsSCD-Ex</strong><br>
<sub>OA 93.6% · SeK 31.7</sub>
</td>
</tr>
</table>

*Figures are as reported in the manuscript. They have not yet been reproduced from this repository.*

### 🧭 Failure Modes Addressed

| Failure mode | Module | Loss term |
|---|---|---|
| Shared encoding hides epoch-specific semantics | Separate CNN streams (`casf/models/casf.py`) | Temporal consistency `L_temp` |
| Changes appear at different scales | MSFFN (`casf/models/msffn.py`) | Scale consistency `L_cons` |
| Directional change is not gated | DbTSAM (`casf/models/dbtsam.py`) | `L_temp` |
| Long-range temporal dependence | CTFN, VisionMamba-style scan (`casf/models/ctfn.py`) | `L_temp` |
| Pseudo-labels are noisy | WS-PLR (`casf/refinement/pseudo_label.py`) | Pseudo-label `L_psu` |

---

## 🏗️ Architecture

<div align="center">

<img src="docs/figures/CASF_framework_figure.png" alt="CASF framework" width="95%">

### Network Overview

```mermaid
graph TB
    A[Image at t1] --> B1[CNN multi-scale stream, epoch 1 - MSFFN]
    A2[Image at t2] --> B2[CNN multi-scale stream, epoch 2 - MSFFN]
    B1 --> C[DbTSAM<br/>epoch-specific spatial attention]
    B2 --> C
    C --> D[Cross-epoch gate<br/>temporal attention]
    D --> E[CTFN<br/>bidirectional VisionMamba-style scan]
    E --> F[CNN decoder]
    F --> G[Change map]
    G -.-> H[WS-PLR<br/>confidence and entropy filter]
    H -.-> I[Training loss]

    style E fill:#99ccff
    style H fill:#ffcc99
```

</div>

### 🧩 Core Components

<details>
<summary><b>1️⃣ MSFFN: Multi-Scale CNN Streams</b> (Click to expand)</summary>

One CNN stream per epoch, with three convolutional branches at full, half and quarter resolution. Sample-wise scale weights come from global average pooling, an MLP and a softmax across scales. The two streams do not share weights.

<p align="center"><img src="docs/figures/Fig_MSFFN.png" alt="MSFFN" width="80%"></p>

</details>

<details>
<summary><b>2️⃣ DbTSAM: Dual-Branch Temporal-Spatial Attention</b> (Click to expand)</summary>

Spatial self-attention over the tokens of each epoch, with separate projections for each epoch. Temporal attention over the two epochs' global descriptors, with projections shared by both epochs, produces a 2 × 2 matrix. Its off-diagonal entries gate each epoch's attended features.

<p align="center"><img src="docs/figures/Fig_DbTSAM.png" alt="DbTSAM" width="80%"></p>

</details>

<details>
<summary><b>3️⃣ CTFN: VisionMamba-Style Selective Scan</b> (Click to expand)</summary>

A bidirectional selective state-space scan over the attended features of both epochs, merged by a linear projection. Input-dependent step size, input and output projections, and a learned negative-diagonal state matrix. It is written in plain PyTorch and does not use the `mamba_ssm` CUDA kernels. The current scan runs over the epoch axis; a scan over image rows and columns is not yet implemented.

<p align="center"><img src="docs/figures/CASF_CTFN.png" alt="CTFN" width="80%"></p>

</details>

<details>
<summary><b>4️⃣ WS-PLR: Weakly Supervised Pseudo-Label Refinement</b> (Click to expand)</summary>

A pixel's pseudo-label is updated only when its confidence passes a threshold that decays over refinement iterations, from τ₀ = 0.95 to τ_min = 0.50 with K = 10 and β = 0.95. Pixels whose normalised entropy exceeds γ = 0.30 are withheld from the pseudo-label loss.

<p align="center"><img src="docs/figures/Fig_WSPLR.png" alt="WS-PLR" width="80%"></p>

</details>

---

## 📊 Datasets

<table>
<tr>
<td width="33%" align="center">

#### 🌾 sKwandaSCD_V1
**Rwanda**

- 📍 Location: three metropolitan areas in Rwanda
- 🛰️ Sensor: Google Earth
- 🔁 Epochs: 2020 (T1) and 2024 (T2)
- 📏 Resolution: 1.07 m
- 🏷️ Classes: eight semantic change categories

</td>
<td width="33%" align="center">

#### 🏙️ SECOND
**Chinese cities**

- 📍 Location: multiple Chinese cities
- 🖼️ Pairs: 2,968 bi-temporal pairs of 512 × 512 patches
- 📏 Resolution: 0.3–0.5 m
- 🏷️ Classes: six semantic categories

</td>
<td width="33%" align="center">

#### 🏘️ LsSCD-Ex
**Nanjing**

- 📍 Location: Nanjing, China
- 🛰️ Sensor: Google Earth
- 🖼️ Pairs: 100 bi-temporal pairs of 2048 × 2048 pixels
- 📏 Resolution: 0.6 m
- 📐 Area: about 471 km²
- 📅 Acquisitions: September 2013 and August 2015

</td>
</tr>
</table>

The datasets are not redistributed in this repository. Each dataset is described by a CSV manifest with the columns `earlier`, `later`, `label` and `trusted`. Paths are relative to the manifest.

### 📁 Manifest Example

```csv
earlier,later,label,trusted
scenes/a_t1.npy,scenes/a_t2.npy,scenes/a_label.npy,1
scenes/b_t1.npy,scenes/b_t2.npy,scenes/b_label.npy,0
```

`trusted = 1` marks ground-truth labels, and `trusted = 0` marks weak labels.

---

## 🚀 Getting Started

### 📋 Requirements

<table>
<tr>
<td>

**Core Dependencies**
```
Python >= 3.10
PyTorch >= 2.2
numpy >= 1.24
```

</td>
<td>

**Additional Packages**
```
pyyaml >= 6.0
pillow, tifffile, pandas
scikit-learn, opencv-python-headless
```

</td>
</tr>
</table>

The manuscript reports experiments with Python 3.11, PyTorch 2.6, CUDA 12.4 and cuDNN 9, using FP16 mixed precision on an NVIDIA RTX 6000 Ada GPU.

### ⚙️ Installation

```bash
# 1️⃣ Clone the repository
git clone https://github.com/BoazGithub/CASF.git
cd CASF

# 2️⃣ Install the package in editable mode
python -m pip install -e ".[dev]"

# 3️⃣ Run the unit tests (CPU)
pytest -q
```

---

## 🎓 Training

```bash
# Train on sKwandaSCD_V1 with the default configuration
python train.py --config configs/casf_sKwandaSCD_V1.yaml

# Override any configuration value
python train.py --config configs/casf_sKwandaSCD_V1.yaml --set optim.epochs=2 data.batch_size=4

# Resume from a checkpoint
python train.py --config configs/casf_sKwandaSCD_V1.yaml --resume runs/casf_sKwandaSCD_V1/last.pt
```

Outputs are written to `runs/<experiment name>/`: `last.pt`, `best.pt` (selected by validation mIoU), `history.json` and a build log.

---

## 🧪 Evaluation & Inference

```bash
# Evaluate on the test split
python test.py --config configs/casf_sKwandaSCD_V1.yaml --checkpoint runs/casf_sKwandaSCD_V1/best.pt

# Predict one scene of any size (tiled, Hann-blended)
python inference.py --config configs/casf_sKwandaSCD_V1.yaml --checkpoint runs/casf_sKwandaSCD_V1/best.pt \
    --earlier scene_t1.npy --later scene_t2.npy --output results/scene

# Parameter count and latency
python benchmark.py --config configs/casf_sKwandaSCD_V1.yaml --size 512
```

### 🐍 Python API

```python
from casf.config import load_config
from casf.factory import build_experiment

config = load_config("configs/casf_sKwandaSCD_V1.yaml", ["optim.epochs=1"])
experiment = build_experiment(config, training=True)
state = experiment.trainer().fit()
print(state.best_miou)
```

---

## 📊 Results

### 🏆 Quantitative Comparison

Results as reported in the manuscript (mean ± standard deviation). **Bold** is best, and underline is the strongest baseline. SeK and SeK₃₇ are defined in the manuscript.

| Method | sKwandaSCD_V1 mIoU | OA | SeK | SECOND mIoU | OA | SeK / SeK₃₇ | LsSCD-Ex mIoU | OA | SeK |
|---|---|---|---|---|---|---|---|---|---|
| ClearSCD | 67.3±18.2† | 84.2±2.5† | 14.1† | 63.8±4.3† | 82.1±0.4† | 11.8 / 10.9† | 69.1±7.0† | 84.7±1.2† | 15.2† |
| HRSCD-S1 | 69.7±15.1 | 85.8±2.1 | 16.3 | 66.2±3.8 | 83.7±0.3 | 13.7 / 12.8 | 71.2±6.4 | 86.3±1.1 | 17.4 |
| HRSCD-S2 | 68.9±16.4 | 85.1±2.3 | 15.8 | 65.4±4.1 | 83.2±0.5 | 13.2 / 12.4 | 70.8±6.9 | 85.9±1.3 | 16.9 |
| ChangeMamba | 72.4±12.8 | 87.3±1.8 | 19.6 | 69.5±3.2 | 85.4±0.2 | 17.1 / 16.2 | 74.8±5.2 | 88.7±0.9 | 21.3 |
| ChangeMask | 74.1±11.2 | 88.2±1.5 | 21.4 | 71.3±2.9 | 86.8±0.4 | 18.9 / 18.0 | 76.3±4.8 | 89.4±0.8 | 23.1 |
| SSCD-1 | 75.8±10.5 | 89.1±1.2 | 23.2 | 73.0±2.5 | 87.5±0.3 | 20.5 / 19.6 | 78.1±4.1 | 90.2±0.7 | 25.0 |
| BiSRNet | 76.5±9.8 | 89.7±1.1 | 24.1 | 74.2±2.2 | 88.1±0.2 | 21.3 / 20.5 | 79.0±3.7 | 90.8±0.6 | 25.8 |
| SCanNet | <u>77.2±9.1</u> | <u>90.1±0.9</u> | <u>25.0</u> | <u>75.1±2.0</u> | <u>88.6±0.2</u> | <u>22.1 / 21.3</u> | <u>79.7±3.2</u> | <u>91.1±0.5</u> | <u>26.6</u> |
| **CASF (Ours)** | **84.8±5.2** | **93.4±0.4** | **30.1** | **81.9±1.1** | **92.3±0.1** | **27.2 / 26.4** | **84.9±2.1** | **93.6±0.3** | **31.7** |

† lower bound.

<p align="center">
  <img src="docs/figures/Three_Panel_Geographic_IoU_HeatmapsF1.png" alt="Geographic mIoU heatmaps" width="95%">
</p>

### 🔍 Qualitative Comparison

<p align="center">
  <img src="docs/figures/CSTLF_SoA_predictions.png" alt="Qualitative comparison with baseline methods" width="95%">
</p>

### 🔄 Per-Change-Type F₁ on sKwandaSCD_V1

| Change type | M₁ | M₂ | M₃ | M₄ | M₅ (CASF) | Δ (pp) | Tc | Pfa (%) |
|---|---|---|---|---|---|---|---|---|
| Urban Dev. | 78.3 | 82.7 | 85.9 | 87.2 | **91.2** | 4.0 | 0.89 | 3.2 |
| Deforestation | 76.8 | 81.4 | 84.6 | 86.1 | **89.7** | 3.6 | 0.92 | 4.1 |
| Water Body | 82.1 | 85.9 | 88.3 | 89.1 | **92.4** | 3.3 | 0.94 | 2.7 |
| Agric. Trans. | 65.2 | 69.8 | 72.1 | 74.6 | **78.4** | 3.8 | 0.86 | 5.8 |
| Grassland | 62.7 | 67.3 | 70.8 | 73.2 | **76.8** | 3.6 | 0.83 | 6.2 |
| Infrastructure | 79.6 | 83.2 | 86.7 | 88.0 | **90.8** | 2.8 | 0.91 | 3.5 |
| Seasonal | 71.4 | 75.8 | 79.2 | 80.7 | **84.1** | 3.4 | 0.88 | 4.6 |
| Disaster | 68.9 | 73.5 | 76.8 | 78.3 | **82.6** | 4.3 | 0.85 | 5.1 |
| **Macro Avg** | 73.1 | 77.5 | 80.5 | 82.2 | **85.8** | 3.6 | 0.89 | 4.4 |
| **Weighted Avg** | 74.8 | 79.1 | 82.3 | 84.0 | **87.2** | 3.2 | 0.90 | 3.9 |

M₁: HRSCD-S1; M₂: ChangeMamba; M₃: BiSRNet; M₄: SCanNet; M₅: CASF (Ours). Δ is the gain over M₄.

### 💡 Ablation Study

The ablations reported in the manuscript's text are:

- **sKwandaSCD_V1 (mIoU):** removing DbTSAM from the full model lowers mIoU from 84.8% to 81.2%, and removing MSFFN from that reduced model lowers it to 79.8%.
- **SECOND (mIoU):** removing MSFFN lowers mIoU by 5.0 points, and removing DbTSAM lowers it by 4.2 points.
- **sKwandaSCD_V1 (F₁, progressive addition):** the base configuration reaches 75.4%, adding DbTSAM gives 77.9%, adding CTFN gives 82.4%, and adding WS-PLR gives 87.2%. The additions are sequential, so the increments are not independent effects.
- **Pseudo-label refinement:** disabling WS-PLR lowers F₁ from 87.2% to 80.9%.

<p align="center">
  <img src="docs/figures/CASF_fig10_ablation_final.png" alt="Module-level feature responses and single-module removal" width="95%">
</p>

---

## 📁 Repository Structure

```
casf/
  config.py              dataclass configuration with YAML and dotted overrides
  registry.py            name-to-class registry for models
  factory.py             builds datasets, model, loss, optimiser and refiner from one config
  functional.py          entropy, confidence and dihedral augmentation helpers
  models/                CNN streams (MSFFN), DbTSAM, CTFN, the CASF network, SCDModel base
  losses/                the four loss terms and the weighted CASFLoss
  refinement/            ThresholdSchedule and PseudoLabelRefiner (WS-PLR)
  data/                  manifests, paired patch datasets, statistics, tiling
  metrics/               ConfusionMatrix with OA, mIoU, macro-F1 and SeK
  engine/                Trainer, Evaluator and TiledPredictor
  utils/                 checkpointing, seeding and logging
configs/                 experiment configurations
docs/figures/            figures used in this README
tests/                   unit and smoke tests (CPU)
train.py  test.py  inference.py  benchmark.py
```

---

## 🔧 Implementation Notes

These choices differ from, or extend, the manuscript:

- **DbTSAM** attends over pooled patch tokens, not every pixel, because full attention is not practical at 256 px.
- **CTFN** scans pooled patch tokens over the epoch axis.
- **Augmentation.** The manuscript lists random horizontal and vertical flips, 90° rotations, random cropping and colour jittering. This implementation uses flips, 90° rotations and brightness jitter, without random cropping.
- **Loss normalisation.** `L_temp` and `L_cons` use means rather than sums.
- **Confidence weights** in `L_psu` are detached from the graph.
- **Round schedule.** Refinement round `k` is assigned to the epoch slice `floor(K · epoch / (total_epochs − 1))`, so the final epoch reaches τ_min. The manuscript does not state this mapping.
- **Early stopping** patience of 20 epochs is an implementation choice.
- **Trusted samples** keep their labels and are excluded from pseudo-labelling.
- **Statistics** are computed on the training split only.

---

## 📝 Citation

If you find this work useful, please cite the manuscript:

```bibtex
@article{mwubahimana_casf,
  author={Mwubahimana, Boaz and Jianguo, Yan and Miao, Dingruibo and Tan, Yumin and Ma, Le and Roy, Swalpa Kumar and Nsanziyera, Ange Felix and Dukundane, Remy and Huang, Xiao and Wang, Ruisheng},
  journal={IEEE Transactions on Geoscience and Remote Sensing},
  title={CASF: Cross-Asymmetric State-Space Framework for Temporal Structural Representation Learning Under Weak Supervision},
  year={2026},
  note={Manuscript under review}
}
```

---

## 🙏 Acknowledgments

*(To be completed with the funding statements from the manuscript.)*

---

## 📞 Contact

**📧 Corresponding Author:**
- **Yan Jianguo**: [jgyan@whu.edu.cn](mailto:jgyan@whu.edu.cn)

---

## 📄 License

*To be decided by the authors. Until a license file is added, all rights are reserved.*
