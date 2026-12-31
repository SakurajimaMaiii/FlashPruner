# FlashPruner

Official implementation of **Fewer Tokens, Fewer Layers: Efficient Vision Token Pruning and On-Policy Distillation to Accelerate VLMs** (NeurIPS 2026).

[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b.svg)](https://arxiv.org/abs/2612.34850)
[![OpenReview](https://img.shields.io/badge/OpenReview-NeurIPS%202026-blue.svg)](https://openreview.net/forum?id=T7WbWqjpqm)

## Overview

FlashPruner is an efficient framework for accelerating Vision-Language Models (VLMs) through vision token pruning and on-policy distillation (OPD).

By reducing redundant visual tokens and leveraging on-policy distillation, FlashPruner aims to improve inference efficiency while preserving the model's multimodal capabilities.

This repository provides implementations for:

- **Inference:** Efficient VLM inference with a configurable vision token retention ratio.
- **Supervised Fine-Tuning (SFT):** Warm-up training of the pruner.
- **On-Policy Distillation (OPD):** Further optimization of the pruner through on-policy distillation.

## Installation

The training pipeline builds upon two open-source frameworks. Please follow their respective installation instructions to set up the required environments.

| Component | Requirements and Installation | License |
| :--- | :--- | :--- |
| SFT | [Qwen-VL-Series-Finetune](https://github.com/2U1/Qwen-VL-Series-Finetune) | [Apache License 2.0](https://github.com/2U1/Qwen-VL-Series-Finetune/blob/master/LICENSE)
| OPD | [KDFlow](https://github.com/songmzhang/KDFlow) | [MIT](https://github.com/songmzhang/KDFlow/blob/main/LICENSE) |
| Evaluation | [lmms-eval](https://github.com/evolvinglmms-lab/lmms-eval) | [MIT](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/main/LICENSE) |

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

### Data Preparation

| Model | Data | 
| --- | ---
| Qwen2.5-VL-7B ([🤗 Qwen/Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct)) | [FineVision](https://huggingface.co/datasets/HuggingFaceM4/FineVision) [LLaVA-Video-178K](https://huggingface.co/datasets/lmms-lab/LLaVA-Video-178K)|
| LLaVA-1.5 ([🤗 liuhaotian/llava-v1.5-7b](https://huggingface.co/liuhaotian/llava-v1.5-7b)) |[llava_v1_5_mix665k.json](https://huggingface.co/datasets/liuhaotian/LLaVA-Instruct-150K/blob/main/llava_v1_5_mix665k.json) |
| LLaVA-Video ([🤗 lmms-lab/LLaVA-Video-7B-Qwen2](https://huggingface.co/lmms-lab/LLaVA-Video-7B-Qwen2)) | [LLaVA-Video-178K](https://huggingface.co/datasets/lmms-lab/LLaVA-Video-178K)|

### Stage 1: Supervised Fine-Tuning (SFT)

Our SFT implementation is built upon [Qwen-VL-Series-Finetune](https://github.com/2U1/Qwen-VL-Series-Finetune).

Please refer to the original repository for environment setup and dataset formatting instructions.

To perform warm-up training of the pruner, run:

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

Please refer to the original repository for environment setup and dataset formatting instructions.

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

## Evaluation

Our evaluation is based on [lmms-eval](https://github.com/evolvinglmms-lab/lmms-eval), a unified evaluation framework for multimodal models.

FlashPruner is integrated into lmms-eval through the `flashpruner_qwen2_5_vl` model backend. The trimmed lmms-eval core, FlashPruner model adapter, evaluation dependencies, and launcher are provided under `eval/`. The current integration supports `Qwen/Qwen2.5-VL-7B-Instruct` only and enforces `batch_size=1`.

### Evaluation Environment

Evaluation requires Python 3.10 or newer and a CUDA-capable GPU. Install a PyTorch build compatible with your CUDA version first, then install the remaining evaluation dependencies:

```bash
pip install -r eval/requirements.txt
```

The launcher adds `eval/lmms-eval` and `infer/src` to `PYTHONPATH`; no package installation or manual `PYTHONPATH` configuration is required. The default attention implementation is PyTorch SDPA, so FlashAttention is not required.

### Run Evaluation

Set the model path and trained pruner checkpoint:

```bash
export MODEL_PATH=/path/to/Qwen2.5-VL-7B-Instruct
export PRUNER_CHECKPOINT=/path/to/pruner.pt
export RETENTION_RATIO=0.10
export GAMMA=6
export EXIT_LAYERS=7
export DEVICE=cuda
export DTYPE=bfloat16
export ATTENTION=sdpa
```

`MODEL_PATH` may be a local directory or the Hugging Face model ID `Qwen/Qwen2.5-VL-7B-Instruct`. `PRUNER_CHECKPOINT` is required; all other variables have the defaults shown above.

Run a small smoke test first:

```bash
bash eval/run_flashpruner.sh \
    --tasks mmbench_en_dev_lite \
    --limit 4 \
    --output_path outputs/flashpruner_smoke
```

Run the full benchmark after the smoke test succeeds:

```bash
bash eval/run_flashpruner.sh \
    --tasks mmbench_en_dev_lite \
    --output_path outputs/flashpruner_mmbench
```

Multiple tasks can be evaluated in one run by separating their names with commas:

```bash
bash eval/run_flashpruner.sh \
    --tasks pope,mmbench_en_dev_lite \
    --output_path outputs/flashpruner_eval
```

The available `--tasks` names are defined by the bundled lmms-eval task configurations. Do not override `--batch_size`; FlashPruner generation currently requires one sample per process.

## Repository Structure

```text
FlashPruner/
├── infer/              # Inference implementation
│   └── run_infer.sh    # Inference entry point
├── eval/               # lmms-eval integration
│   ├── lmms-eval/      # Trimmed lmms-eval core and task definitions
│   ├── requirements.txt
│   └── run_flashpruner.sh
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
- [lmms-eval](https://github.com/evolvinglmms-lab/lmms-eval)

We sincerely thank the authors and contributors of these projects for their valuable contributions to the open-source community.

## Citation

If you find our work useful in your research, please consider citing:

```bibtex
@inproceedings{wang2026fewer,
    title     = {Fewer Tokens, Fewer Layers: Efficient Vision Token Pruning and On-Policy Distillation to Accelerate {VLM}s},
    author    = {Shuai Wang and Shitong Shao and Qi Xuan and Zhaowei Zhu and Jiaheng Wei},
    booktitle = {The Fortieth Annual Conference on Neural Information Processing Systems},
    year      = {2026},
    url       = {https://openreview.net/forum?id=T7WbWqjpqm}
}
```
