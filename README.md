# FlashPruner

Official implementation of **Fewer Tokens, Fewer Layers: Efficient Vision Token Pruning and On-Policy Distillation to Accelerate VLMs** (NeurIPS 2026).

[![Paper](https://img.shields.io/badge/arXiv-Paper-b31b1b.svg)](https://arxiv.org/abs/2612.34850)
[![OpenReview](https://img.shields.io/badge/OpenReview-NeurIPS%202026-blue.svg)](https://openreview.net/forum?id=T7WbWqjpqm)

## Overview

FlashPruner is an efficient framework for accelerating Vision-Language Models (VLMs) through vision token pruning and on-policy distillation (OPD).

By reducing redundant visual tokens and leveraging on-policy distillation, FlashPruner aims to improve inference efficiency while preserving the model's multimodal capabilities.

This repository provides the implementation of:

- **Inference:** Efficient VLM inference with a configurable vision token retention ratio.
- **Supervised Fine-Tuning (SFT):** Warm-up training of the pruner.
- **On-Policy Distillation (OPD):** Further optimization of the pruner through on-policy distillation.

## Installation

The training pipeline is built upon two existing open-source frameworks. Please follow their respective installation instructions to set up the required environments:

| Component | Requirements and Installation |
| :--- | :--- |
| SFT | [Qwen-VL-Series-Finetune](https://github.com/2U1/Qwen-VL-Series-Finetune) |
| OPD | [KDFlow](https://github.com/songmzhang/KDFlow) |

We recommend using separate environments for SFT and OPD to avoid potential dependency conflicts.

## Quick Start

### Inference Demo

To run inference with a trained FlashPruner checkpoint:

```bash
cd ./infer

MODEL_PATH=Qwen/Qwen2.5-VL-7B-Instruct \
PRUNER_CHECKPOINT=/path/to/opd-output/pruner.pt \
RETENTION_RATIO=0.10 \
bash run_infer.sh \
    --image /path/to/image.jpg \
    --prompt "Describe the image."
```

The main configuration parameters are:

| Parameter | Description |
| :--- | :--- |
| `MODEL_PATH` | Hugging Face model ID or local path to the base VLM. |
| `PRUNER_CHECKPOINT` | Path to the trained pruner checkpoint. |
| `RETENTION_RATIO` | Fraction of visual tokens to retain. For example, `0.10` retains 10% of the visual tokens. |
| `--image` | Path to the input image. |
| `--prompt` | Input text prompt. |

## Training

The training pipeline consists of two stages: supervised fine-tuning (SFT) for warm-up, followed by on-policy distillation (OPD).

```text
Base VLM
    |
    v
Stage 1: SFT (Warm-up)
    |
    v
SFT Pruner Checkpoint
    |
    v
Stage 2: On-Policy Distillation
    |
    v
Final Pruner Checkpoint
    |
    v
Efficient Inference
```

### Stage 1: Supervised Fine-Tuning (SFT)

Our SFT implementation is built upon [Qwen-VL-Series-Finetune](https://github.com/2U1/Qwen-VL-Series-Finetune).

Please follow the original repository for environment setup and training data preparation.

To perform warm-up training:

```bash
cd ./SFT

MODEL_ID=/path/to/Qwen2.5-VL-7B-Instruct \
DATA_PATH=/path/to/sft.json \
IMAGE_FOLDER=/path/to/images \
OUTPUT_DIR=/path/to/sft-output \
bash run_sft.sh
```

| Parameter | Description |
| :--- | :--- |
| `MODEL_ID` | Path to the pretrained base VLM. |
| `DATA_PATH` | Path to the SFT training dataset. |
| `IMAGE_FOLDER` | Directory containing the training images. |
| `OUTPUT_DIR` | Directory for saving training outputs. |

The resulting pruner checkpoint is used to initialize the pruner in the subsequent OPD stage.

### Stage 2: On-Policy Distillation (OPD)

Our OPD implementation is built upon [KDFlow](https://github.com/songmzhang/KDFlow).

Please refer to the original repository for environment setup and data preparation.

Initialize the pruner with the checkpoint obtained from Stage 1 and launch on-policy distillation:

```bash
cd ./OPD

MODEL_PATH=/path/to/Qwen2.5-VL-7B-Instruct \
TEACHER_PATH=/path/to/Qwen2.5-VL-7B-Instruct \
PRUNER_CHECKPOINT=/path/to/sft-output/pruner.pt \
DATA_PATH=/path/to/opd-data.json \
IMAGE_KEY=image \
OUTPUT_DIR=/path/to/opd-output \
bash run_opd.sh
```

| Parameter | Description |
| :--- | :--- |
| `MODEL_PATH` | Path to the student VLM. |
| `TEACHER_PATH` | Path to the teacher VLM. |
| `PRUNER_CHECKPOINT` | Path to the pruner checkpoint from Stage 1. |
| `DATA_PATH` | Path to the OPD training dataset. |
| `IMAGE_KEY` | Key corresponding to image inputs in the dataset. |
| `OUTPUT_DIR` | Directory for saving OPD training outputs. |

After training, the resulting pruner checkpoint can be used directly for inference, as described in [Quick Start](#quick-start).

## Repository Structure

```text
FlashPruner/
├── infer/              # Inference implementation
│   └── run_infer.sh    # Inference entry point
├── SFT/                # Supervised fine-tuning
│   └── run_sft.sh      # SFT training script
├── OPD/                # On-policy distillation
│   └── run_opd.sh      # OPD training script
└── README.md
```

## Acknowledgements

Our implementation builds upon the following excellent open-source projects:

- [Qwen-VL-Series-Finetune](https://github.com/2U1/Qwen-VL-Series-Finetune)
- [KDFlow](https://github.com/songmzhang/KDFlow)

We sincerely thank their authors and contributors for making their work publicly available.

## Citation

If you find our work useful in your research, please consider citing:

```bibtex
@inproceedings{wang2026fewer,
    title     = {Fewer Tokens, Fewer Layers: Efficient Vision Token
                 Pruning and On-Policy Distillation to Accelerate {VLM}s},
    author    = {Shuai Wang and Shitong Shao and Qi Xuan and
                 Zhaowei Zhu and Jiaheng Wei},
    booktitle = {The Fortieth Annual Conference on Neural
                 Information Processing Systems},
    year      = {2026},
    url       = {https://openreview.net/forum?id=T7WbWqjpqm}
}
```
