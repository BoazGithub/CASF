# CASF: Cross-Asymmetric State-Space Framework for Weakly Supervised Semantic Change Detection

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-orange)](requirements.txt)
[![CI](https://github.com/BoazGithub/CASF/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)

Official PyTorch implementation of **CASF**, a Siamese network for semantic change detection
(SCD) trained from weak, partially labelled change maps. CASF breaks the symmetry between the two
epochs: a dual-branch temporal attention module and a bidirectional selective state-space scan
treat the earlier and later images differently. A weakly supervised pseudo-label refinement
(WS-PLR) schedule then grows the labelled set during training.

> **Status.** The code is complete and unit-tested on CPU. Full training on the benchmark datasets
> has not yet been run in this repository. Numbers in [Results](#results) are those reported in the
> manuscript, not reproduced here.

## Latest News

- The repository is structured as an installable package with one class per responsibility.
- The reference implementation of the manuscript is in `casf/`. Deviations from the paper that are
  needed for practical training are listed in [Implementation Notes](#implementation-notes).

## Authors and Affiliations

Boaz Mwubahimana, Jianguo Yan, and co-authors. State Key Laboratory of LIESMARS, Wuhan University.
*(Author list to be confirmed against the submitted manuscript.)*

## Abstract

Semantic change detection needs pixel-level change categories between two epochs, and dense
annotation is expensive. CASF treats the two epochs asymmetrically, models change across scales,
and refines weak labels during training. The package exposes each component as a separately
tested module so that other groups can reuse parts of the method.

## Key Features

| Failure mode in weakly supervised SCD | Module | Loss term |
|---|---|---|
| Symmetric treatment of the two epochs hides directional change | `casf/models/dbtsam.py` (DbTSAM) | Temporal consistency `L_temp` |
| Change objects appear at different scales | `casf/models/msffn.py` (MSFFN) | Scale consistency `L_cons` |
| Long-range temporal dependencies are lost in a Siamese encoder | `casf/models/ctfn.py` (CTFN) | `L_temp` |
| Sparse labels leave most pixels unsupervised | `casf/refinement/pseudo_label.py` (WS-PLR) | Pseudo-label `L_psu` |
| Pseudo-labels are noisy early in training | `ThresholdSchedule`, entropy budget | Confidence-weighted `L_psu` |

## Architecture

```mermaid
flowchart LR
    A["Image at t1"] --> E["Shared Siamese encoder (MSFFN)"]
    B["Image at t2"] --> E
    E --> D["DbTSAM: spatial and temporal attention"]
    D --> C["CTFN: bidirectional state-space scan over epochs"]
    C --> H["Fused state map"]
    H --> P["Segmentation decoder"]
    P --> Y["Change map"]
    Y -. "confidence and entropy" .-> R["WS-PLR refinement buffer"]
    R -. "pseudo-labels" .-> L["Training loss"]
```

<details>
<summary><b>Core components</b></summary>

- **MSFFN** (`casf/models/msffn.py`): three convolutional branches at scales 1, 2 and 4, with
  sample-wise scale weights from global pooling, an MLP and a softmax across scales.
- **DbTSAM** (`casf/models/dbtsam.py`): spatial self-attention over pooled patch tokens and temporal
  attention over per-epoch descriptors. The temporal attention yields a 2 x 2 matrix whose
  off-diagonal entries gate the attended features of each epoch.
- **CTFN** (`casf/models/ctfn.py`): a pure-PyTorch selective state-space scan run forwards and
  backwards over the two epochs, merged by a linear layer. No `mamba_ssm` dependency is needed.
- **WS-PLR** (`casf/refinement/pseudo_label.py`): keeps one label map per training patch. A pixel's
  label is updated only when its confidence passes the round's threshold, and withheld from the
  loss when its normalised entropy exceeds the budget.

</details>

## Installation

```bash
git clone https://github.com/BoazGithub/CASF.git
cd CASF
python -m pip install -e ".[dev]"
pytest -q
```

A CUDA build of PyTorch is recommended for training. The test suite runs on the CPU.

## Datasets

| Dataset | Configuration | Notes |
|---|---|---|
| sKwandaSCD_V1 | `configs/casf_sKwandaSCD_V1.yaml` | Class count marked `VERIFY` in the config |
| SECOND | `configs/casf_SECOND.yaml` | Class count marked `VERIFY` in the config |

Datasets are not redistributed. Each one is described by a CSV manifest with the columns
`earlier`, `later`, `label` and `trusted`. Paths are relative to the manifest. `trusted = 1` marks
samples whose labels are ground truth, and `trusted = 0` marks weakly labelled samples. The
manifest format is read by `casf/data/manifest.py`.

## Training

```bash
python train.py --config configs/casf_sKwandaSCD_V1.yaml
python train.py --config configs/casf_sKwandaSCD_V1.yaml --set optim.epochs=2 data.batch_size=4
python train.py --config configs/casf_sKwandaSCD_V1.yaml --resume runs/casf_sKwandaSCD_V1/last.pt
```

Any configuration value can be overridden with `--set key.path=value`. Outputs are written to
`runs/<experiment name>/`: `last.pt`, `best.pt` (selected by validation mIoU), `history.json`, and a
build log. Channel statistics are estimated from the training split on the first run and stored
next to the dataset.

## Evaluation and Inference

```bash
python test.py --config configs/casf_sKwandaSCD_V1.yaml --checkpoint runs/casf_sKwandaSCD_V1/best.pt
python inference.py --config configs/casf_sKwandaSCD_V1.yaml --checkpoint runs/casf_sKwandaSCD_V1/best.pt \
    --earlier scene_t1.npy --later scene_t2.npy --output results/scene
python benchmark.py --config configs/casf_sKwandaSCD_V1.yaml --size 512
```

`test.py` writes `test_metrics.json`. `inference.py` tiles a scene of any size into overlapping
patches, blends the probabilities with a Hann window, and writes label and confidence maps.

## Python API

```python
from casf.config import load_config
from casf.factory import build_experiment

config = load_config("configs/casf_sKwandaSCD_V1.yaml", ["optim.epochs=1"])
experiment = build_experiment(config, training=True)
state = experiment.trainer().fit()
print(state.best_miou)
```

Models are registered by name, so a new architecture only needs a `@MODEL_REGISTRY.register("name")`
decorator and a `SCDModel` subclass. Losses, the refiner and the metrics are plain classes that
can be used without the training loop.

## Results

Values below are those reported in the manuscript for CASF. They have not been reproduced with
this repository yet.

| Dataset | mIoU | OA | SeK |
|---|---|---|---|
| sKwandaSCD_V1 | 84.8 | 93.4 | 30.1 |

## Repository Structure

```
casf/
  config.py              dataclass configuration with YAML and dotted overrides
  registry.py            name-to-class registry for models
  factory.py             builds datasets, model, loss, optimiser and refiner from one config
  functional.py          entropy, confidence and dihedral augmentation helpers
  models/                MSFFN, DbTSAM, CTFN, the CASF network, and the SCDModel base class
  losses/                the four loss terms and the weighted CASFLoss
  refinement/            ThresholdSchedule and PseudoLabelRefiner (WS-PLR)
  data/                  manifests, paired patch datasets, statistics, tiling
  metrics/               ConfusionMatrix with OA, mIoU, macro-F1 and SeK
  engine/                Trainer, Evaluator and TiledPredictor
  utils/                 checkpointing, seeding and logging
configs/                 experiment configurations
tests/                   unit and smoke tests (CPU)
train.py  test.py  inference.py  benchmark.py
```

## Implementation Notes

The following choices differ from, or extend, the manuscript. They are needed to run the method at
256 px patches on current GPUs, or they fill details the manuscript does not give.

- **DbTSAM** attends over pooled patch tokens rather than all `H x W` pixels. Full pixel attention is
  not practical at this patch size. The pooling size is `model.attention_patch_size`.
- **CTFN** scans pooled patch tokens rather than individual pixels (`model.scan_patch_size`).
- **Loss normalisation.** `L_temp` and `L_cons` use means rather than sums.
- **Confidence weights** in `L_psu` are detached from the graph.
- **Round schedule.** Refinement round `k` is assigned to the epoch slice
  `floor(K * epoch / (total_epochs - 1))`, so the final epoch reaches the last threshold `tau_min`.
  The manuscript does not state this mapping.
- **Early stopping** uses a patience of 20 epochs (`optim.patience`), which is a choice of this
  implementation.
- **Augmentation** is applied consistently to both epochs. Before pseudo-labels are stored, the
  augmentation is inverted with the dihedral group, so the buffer always holds labels in the
  original orientation.
- **Trusted samples** keep their labels and are excluded from pseudo-labelling.
- **Statistics** are computed on the training split only.

## Reproducing Experiments

Experiments are fully specified by a configuration file and the seed in it. To run an ablation, copy
the configuration and change the relevant `model.*` or `pseudo_label.*` value with `--set`.

## Citation

```bibtex
@article{mwubahimana_casf,
  title   = {Breaking Temporal Symmetry in Semantic Change Detection: Cross-Asymmetric Spatio-Temporal
             Structural Representation Learning Under Weak Supervision},
  author  = {Mwubahimana, Boaz and Yan, Jianguo},
  journal = {To be decided},
  year    = {2026},
  note    = {Under review}
}
```

## License

To be decided by the authors. Until a license file is added, all rights are reserved.

## Contact

Boaz Mwubahimana, State Key Laboratory of LIESMARS, Wuhan University.
