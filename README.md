<div align="center">

# Advanced Machine Learning

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](requirements-hw2.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8-EE4C2C?logo=pytorch&logoColor=white)](pretrain/model.py)
[![License](https://img.shields.io/badge/License-MIT-168B62)](LICENSE)

[Pretraining](pretrain/) · [Supervised Fine-Tuning](sft/) · [Reinforcement Learning](rl/)

</div>

Assignments, experiments, and reports for Advanced Machine Learning at Tsinghua University, taught by Prof. Jie Tang. The course covers large language models, including scaling laws, architectures, systems, data, pretraining, post-training, agents, evaluation, and self-evolution.

## Project overview

This repository follows a decoder-only Transformer from learning a vocabulary on TinyStories to solving math word problems on GSM8K. The post-training stages share a [verifier](sft/verifier.py) that checks the response format and compares the final answer against the reference.

| Stage | What the code does | Entry points |
| --- | --- | --- |
| Tokenization | Train a byte-level BPE tokenizer and inspect how it encodes text. | [Tokenizer](tokenizer/bpe.py) · [Guide](tokenizer/README.md) |
| Pretraining | Train a Transformer with next-token prediction and study how loss scales with model size. | [Model](pretrain/model.py) · [Training](pretrain/README.md) · [Scaling laws](pretrain/SCALING.md) |
| Supervised fine-tuning | Extend the vocabulary for dialogue and train on worked solutions with loss applied only to assistant responses. | [Chat template](sft/chat.py) · [Training](sft/train.py) |
| Reinforcement learning | Sample groups of solutions and use verified answers as rewards for GRPO with verl. | [Rollout](rl/rollout.py) · [Reward](rl/reward.py) · [Training](rl/train.py) |

## Course materials

- [Assignment 1](assignment/aml-hw1.pdf) · Tokenization, language modeling, and scaling laws
- [Assignment 2](assignment/aml-hw2.pdf) · Supervised fine-tuning and reinforcement learning with verifiable rewards
- [Reports](docs/) · Written coursework

## Environment

The training scripts target Linux with NVIDIA GPUs. For post-training, start with Python 3.12 and a CUDA-enabled build of PyTorch 2.8, then install the [HW2 dependencies](requirements-hw2.txt).

```bash
python -m pip install -r requirements.txt
```

The SFT and GRPO launchers assume two GPUs and local datasets and checkpoints. Check the paths in the launchers before running them on another machine.

## License

The code is released under the [MIT License](LICENSE).
