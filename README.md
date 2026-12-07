# TreeFormer

[![CI](https://github.com/BoazGithub/TreeFormer/actions/workflows/ci.yml/badge.svg)](https://github.com/BoazGithub/TreeFormer/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-orange)
![License](https://img.shields.io/badge/license-MIT-green)

**TreeFormer** estimates canopy height for every pixel of a 0.5 m aerial
RGB-NIR image. A LiDAR-derived canopy height model (CHM) is used only as the
training and evaluation label. The network never receives LiDAR at inference
time, so a trained model can be applied to imagery alone.

![Graphical abstract of TreeFormer](https://github.com/user-attachments/assets/31bbce30-1e99-42ef-9a91-a5fcec4b88ba)

## Contents

- [Results](#results)
- [How it works](#how-it-works)
- [Installation](#installation)
- [Data](#data)
- [Quick start](#quick-start)
- [Command reference](#command-reference)
- [Outputs](#outputs)
- [Configuration](#configuration)
- [Reproducing the paper](#reproducing-the-paper)
- [Implementation notes](#implementation-notes)
- [Repository layout](#repository-layout)
- [Tests](#tests)
- [Citation](#citation)
- [License](#license)

## Results

Scores on the sKwanda3D_V1 benchmark and zero-shot transfer, as reported in
the manuscript:

| Setting | Split | RMSE (m) | R² |
|---|---|---|---|
| Urban, in-domain | Southwest Kigali (test) | 3.17 | 0.691 |
| Rural, unseen during training | Northwest Kigali | | 0.72 |
| Zero-shot transfer | Brisbane, Australia | | 0.668 |

Canopy-mask scores at a 2 m threshold are computed by `evaluate` and reported
in the manuscript against 15 retrained baselines.

![Sparse and dense predictions from TreeFormer](https://github.com/user-attachments/assets/f2af0126-23eb-41ec-9a1f-579f2e2be4c3)

<!--
Demo GIFs: add them here once recorded from real model outputs, for example
  ![Training progress](docs/figures/training.gif)
  ![Prediction sweep over the test tiles](docs/figures/predictions.gif)
Save them under docs/figures/ and commit them with the README.
-->

## How it works

The model has two streams that run in parallel and are merged before decoding.

- **Local stream.** A residual convolutional encoder in the ResNet-34 layout
  captures crown texture and fine shape.
- **Global stream.** A context-aware vision transformer splits the patch into
  16 by 16 tokens and models relationships across the whole patch. A learned
  gate scores each token, and only the highest-scoring share is kept.
- **Adaptive Global Context Fusion.** A learned gate decides how much each
  pixel draws from each stream.
- **Feature Disparity Boosting.** Repeated attention on regions where features
  change sharply, such as crown edges and shadows.
- **Edge-informed height head.** Predicts crown boundaries and uses them to
  sharpen the decoder features before producing the height map.

![TreeFormer architecture](https://github.com/user-attachments/assets/7a58bb19-28c2-49d1-a922-3fb7df194998)

Training minimises three terms: a masked height error, a boundary loss, and an
auxiliary height loss on each decoder level.

## Installation

```bash
git clone https://github.com/BoazGithub/TreeFormer.git
cd TreeFormer
pip install -e ".[dev]"
```

Requirements: Python 3.10 or newer, PyTorch 2.3 or newer, and NumPy. A CUDA GPU
is recommended for full-size 512 by 512 patches; CPU works for the synthetic
demo and the tests.

## Data

Two releases of the data are available:

- Training dataset: <https://drive.google.com/drive/folders/16GWFKszvQOwDsYH3xZ9o-UtpNQvBm3?usp=drive_link>
- Raw dataset: <https://drive.google.com/drive/folders/1RpF7dNi3lO_p2NjZoU0SjSrvdUZb9?usp=drive_link>

Place the training release in the layout below:

```
data/sKwanda3D_V1/
    train/images/*.npy    (4, H, W) float32: red, green, blue, near-infrared
    train/chm/*.npy       (H, W) float32: canopy height in metres
    val/images/, val/chm/
    test/images/, test/chm/
```

Image and height files share a file name. A height value that is NaN or
negative counts as "no label", and those pixels are ignored by the loss and by
every metric.

## Quick start

Check the whole pipeline on random data first:

```bash
python -m treeformer.cli make-synthetic --root data/demo --size 64
python -m treeformer.cli init-config --out configs/default.json
python -m treeformer.cli train --config configs/default.json --root data/demo --out runs/demo --epochs 2
python -m treeformer.cli evaluate --checkpoint runs/demo/best.pt --split test --root data/demo
```

Train on the benchmark and export predictions:

```bash
python -m treeformer.cli train --config configs/default.json --root data/sKwanda3D_V1 --out runs/sKwanda
python -m treeformer.cli evaluate --checkpoint runs/sKwanda/best.pt --split test --root data/sKwanda3D_V1 --save-predictions
```

## Command reference

| Command | Purpose | Main options |
|---|---|---|
| `init-config` | Write the default configuration | `--out` |
| `make-synthetic` | Create random patches with the benchmark layout | `--root`, `--size`, `--n-train`, `--n-val`, `--n-test`, `--seed` |
| `train` | Train and checkpoint each epoch | `--config`, `--root`, `--out`, `--epochs` |
| `evaluate` | Score a checkpoint on one split | `--checkpoint`, `--split`, `--root`, `--save-predictions` |

Run `python -m treeformer.cli <command> --help` for the full list.

## Outputs

Each run folder contains:

- `config.json`: the exact settings used.
- `history.json`: per-epoch training loss, learning rate, and validation metrics.
- `last.pt` and `best.pt`: checkpoints. `best.pt` holds the lowest validation RMSE.
- `metrics_<split>.json`: regression (RMSE, MAE, R²) and canopy-mask (precision,
  recall, F1, IoU, mIoU) scores from `evaluate`.
- `predictions_<split>/*.npy`: one height map per patch, when `--save-predictions` is given.

## Configuration

`configs/default.json` is written by `init-config`. It has four sections:

- `data`: root folder, batch size, workers, and the two label thresholds (2 m).
- `model`: network widths, ViT width and depth, gating ratio, and module settings.
- `loss`: weights of the height, edge, and auxiliary losses.
- `train`: epochs, learning rate, weight decay, gradient clipping, mixed precision,
  seed, and output folder.

Any setting can be changed in the JSON file. The checkpoint stores the
configuration it was trained with, so `evaluate` uses the same model settings.

## Reproducing the paper

Use `configs/default.json` with the sKwanda3D_V1 splits and seed 42. Some
settings are not stated in the manuscript and are set to defaults that should
be checked against the original runs: learning rate, weight decay, ViT width and
depth, FDBM iterations, and auxiliary-loss weights.

## Implementation notes

These choices differ from the manuscript and are listed so that results can be
interpreted correctly:

- Augmentation uses horizontal and vertical flips, 90-degree rotations, and
  brightness, contrast, and noise changes. Arbitrary rotations, scaling, and
  gamma correction are not implemented.
- Edge labels mark height jumps above the threshold between neighbouring pixels.
  This replaces the Canny detector.
- The local stream uses stages 1 to 3 of the ResNet-34 layout, so its output
  stride is 16 and matches the transformer tokens.
- Sparse gating keeps the highest-scoring share of tokens and scales them by
  their gate values.

## Repository layout

```
treeformer/
    config.py        settings as dataclasses, loadable from JSON
    data/            dataset, channel statistics, synthetic demo data
    models/          encoder, context-aware ViT, fusion, disparity, edge head
    losses.py        height, edge, and auxiliary losses
    metrics.py       regression and canopy-mask metrics
    engine.py        training loop, validation, prediction export
    cli.py           command-line interface
tests/               unit and end-to-end tests
configs/             default configuration
.github/workflows/   continuous integration
```

## Tests

```bash
pytest
```

The tests cover output shapes, the input-size rule, gradient flow, metric
values, dataset items, and an end-to-end run from synthetic data through
training and evaluation. They run on CPU.

## Citation

If you use TreeFormer, please cite the paper. A citation entry is in
[`CITATION.cff`](CITATION.cff). The reference is:

Mwubahimana, B. et al. TreeFormer: Cross-Structural Representation Learning for
LiDAR-Supervised Canopy Height Estimation. *Journal of Remote Sensing* (under review).

## License

Released under the [MIT License](LICENSE).
