<div align="center">

<h1><b>Breaking Temporal Symmetry in Semantic Change Detection:<br>Cross-Asymmetric Spatio-Temporal Representation Learning Under Weak Supervision</b></h1>

<p>
  <a href="#">
    <img src="https://img.shields.io/badge/Code-Coming%20soon-blue?logo=github" alt="Code"/>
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

## Authors

Boaz Mwubahimana, Dingruibo Miao<sup>*</sup>, Yan Jianguo<sup>*</sup>, Yumin Tan, Le Ma, Swalpa Kumar Roy, Ange Felix Nsanziyera, Dukundane R, Xiao Huang, Ruisheng Wang

<sup>*</sup> Corresponding authors: [miaodrb@whu.edu.cn](mailto:miaodrb@whu.edu.cn) | [jgyan@whu.edu.cn](mailto:jgyan@whu.edu.cn)

---

## Overview

Semantic change detection (SCD) from bi-temporal, high-resolution remote sensing imagery is a directional problem: land cover changes from a preceding state to a later one. Most Siamese-style methods encode both dates with the same symmetric encoder, which weakens the detection of directional transitions and makes the model sensitive to differences in appearance between dates. Dense pixel-level annotation is also costly, and the labels that are available are dominated by unchanged pixels.

This work proposes the **Cross-Asymmetric State-Space Framework (CASF)**, a weakly supervised architecture that learns asymmetric temporal representations, multi-scale spatial context, and sequential semantic dependencies together. CASF is built around three ideas:

- an **asymmetric dual-branch attention** module that couples spatial and temporal features through multiplicative gating, with epoch-specific descriptors;
- a **cross-temporal fusion network** that runs a bidirectional VisionMamba selective scan over the two epochs, so that gradual and abrupt transitions are both captured;
- an **uncertainty-aware pseudo-label refinement** (WS-PLR) that combines class-adaptive confidence thresholds with entropy-gated filtering to suppress noisy supervision and the dominance of non-change pixels.

Across three benchmarks (the proposed sKwandaSCD\_V1 dataset, SECOND, and LsSCD-Ex), CASF outperforms eight comparison methods on mean IoU, overall accuracy, and Separated Kappa (SeK). See [Results](#quantitative-results).

---

## Method Summary

| Module | Role |
|---|---|
| **MSFFN** (Multi-Scale Feature Fusion Network) | Three CNN branches at full, half and quarter resolution. Fine boundaries, plot-level blocks and district-scale patches are captured at the scales where the change classes separate. |
| **DbTSAM** (Dual-Branch Temporal-Spatial Attention Mechanism) | Spatial branch for intra-epoch context. Temporal branch with epoch-specific descriptors that are not shared between T1 and T2. The two are coupled by multiplicative gating. |
| **CTFN** (Cross-Temporal Fusion Network) | Bidirectional VisionMamba selective scan over the two epochs. The step size and the projections are computed from each epoch's attended features. |
| **WS-PLR** (Weakly Supervised Pseudo-Label Refinement) | Three stages: confidence-based selection with class-wise thresholds, iterative refinement, and entropy-gated rejection of uncertain pixels. |

Training combines four terms, L_total = λ₁·L_sup + λ₂·L_psu + λ₃·L_temp + λ₄·L_cons: a class-weighted supervised term, a confidence-weighted pseudo-label term, a temporal smoothness term on the fused features, and a multi-scale consistency term (KL divergence between pooled features at two scales). The equations are in the manuscript, Section 3.

---

## Datasets

| Dataset | Description | Source |
|---|---|---|
| **sKwandaSCD\_V1** | 512 × 512 bi-temporal patches at 1.07 m from Google Earth, 2020–2024. Three metropolitan areas in Rwanda, 75,000 km². Eight semantic change categories. Weak supervision from aggregated global land-cover (GLC) products (ESA, ESRI, NLA). | This work |
| **SECOND** | 2,968 pairs of 512 × 512 patches from several Chinese cities, 0.3–0.5 m, six semantic categories. Evaluated for both BCD (mIoU) and SCD (SeK, SeK₃₇). | Yang et al., IEEE TGRS 2023 |
| **LsSCD-Ex** | Google Earth images from 2013 and 2015 at 0.6 m over Nanjing, about 471 km². 100 annotated pairs of 2048 × 2048 pixels, labeled by remote sensing experts. | Tang et al., JAG 2026 |

**Splits and preprocessing.** Each dataset is divided into 70% training, 15% validation and 15% test using spatially disjoint regions, to avoid leakage between neighbouring samples. Images are cropped into 256 × 256 patches with 50% overlap for training and non-overlapping tiles for inference. Augmentations are flips, 90° rotations, random cropping and colour jitter, applied identically to both dates.

---

## Training Settings

These are the settings reported in the manuscript and used for all methods:

| Setting | Value |
|---|---|
| Optimizer | AdamW, initial learning rate 1 × 10⁻⁴, cosine annealing |
| Weight decay | 1 × 10⁻⁴ |
| Batch size | 16 |
| Epochs | 200, with early stopping on validation mIoU |
| Precision | Mixed precision (FP16, AMP) |
| WS-PLR threshold | τ₀ = 0.95, decay β = 0.95 over K = 10 refinement iterations, τ_min = 0.50 |
| Entropy rejection budget | γ = 0.30 |
| Software | Python 3.11, PyTorch 2.6, CUDA 12.4, cuDNN 9 |
| Hardware | NVIDIA RTX 6000 Ada (48 GB), AMD Threadripper PRO 5995WX, 160 GB RAM |

Results are reported as mean ± standard deviation over five random seeds.

---

## Quantitative Results

Mean IoU (mIoU), overall accuracy (OA) and Separated Kappa (SeK), in %. Bold is best, underline is the strongest baseline. Full results with standard deviations are in the main results table of the manuscript.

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
| **CASF (Ours)** | **84.8** | **93.4** | **30.1** | **81.9** | **92.3** | **27.2** | **84.9** | **93.6** | **31.7** |

In the manuscript, CASF improves mIoU by up to 8.3 percentage points and SeK by up to 5.1 percentage points over the strongest baseline, while using 23% less computation than the strongest baselines.

### Comparison Methods

| Method | Reference |
|:---|:---|
| ClearSCD | Tang et al., 2024 |
| HRSCD-S1 / HRSCD-S2 | [Daudt et al., CVIU 2019](https://doi.org/10.1016/j.cviu.2019.07.003) |
| ChangeMamba | Chen et al., IEEE TGRS 2024 |
| ChangeMask | [Zheng et al., ISPRS JPRS 2022](https://doi.org/10.1016/j.isprsjprs.2021.10.015) |
| SSCD-1 | Zheng et al., 2021 |
| BiSRNet | [Ding et al., IEEE TGRS 2022](https://doi.org/10.1109/TGRS.2022.3154390) |
| SCanNet | Ding et al., 2022 |

---

## Code and Weights

The code and pretrained weights will be released with the paper. The repository link will be added here once it is public.

The sKwandaSCD\_V1 dataset is available on request (see Contact).

---

## Citation

If you use CASF or the sKwandaSCD\_V1 dataset, please cite:

```bibtex
@article{mwubahimana2026casf,
  title   = {Breaking Temporal Symmetry in Semantic Change Detection:
             Cross-Asymmetric Spatio-Temporal Representation Learning
             Under Weak Supervision},
  author  = {Mwubahimana, Boaz and Miao, Dingruibo and Yan, Jianguo and others},
  journal = {Under Review},
  year    = {2026}
}
```

*This entry will be updated with journal and DOI details upon acceptance.*

---

## Contact

For questions, dataset access, or collaboration, contact **Boaz Mwubahimana** at [aiboaz1896@gmail.com](mailto:aiboaz1896@gmail.com).

---

## License

Released for non-commercial and research purposes only. For commercial use, contact the corresponding authors.

---

## Acknowledgement

This work was supported by the Planetary Science Research Group at the State Key Laboratory of Information Engineering in Surveying, Mapping and Remote Sensing (LIESMARS), Wuhan University. The authors thank the National Land Authority of Rwanda (NLA), ESA, and USGS for satellite imagery and reference datasets, and the providers of the SECOND and LsSCD-Ex benchmarks.
