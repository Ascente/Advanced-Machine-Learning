"""Deterministic GSM8K splits and assistant-only next-token targets."""

from dataclasses import dataclass
import random

import numpy as np
import torch
from datasets import load_dataset

from .chat import QUESTION
from .gsm8k import chat_reference
from .verifier import score_chat, strict_answer


@dataclass
class Example:
    index: int
    question: str
    reference: str
    gold: str
    prompt: list[int]
    response: list[int]


def load_examples(directory, tokenizer, seed, max_length=512):
    files = {name: str(directory / "main" / f"{name}-00000-of-00001.parquet")
             for name in ("train", "test")}
    data = load_dataset("parquet", data_files=files)
    if len(data["train"]) != 7473 or len(data["test"]) != 1319:
        raise ValueError("Expected the official GSM8K main split sizes")
    rng = random.Random(seed)
    val = set(rng.sample(range(4, 7473), 500))
    train = [i for i in range(7473) if i not in val]
    indices = {"train": train, "val": sorted(val), "test": list(range(1319)),
               "train_sample": sorted(rng.sample(train, 500))}
    examples = {}
    seen = set()
    for split, dataset in data.items():
        samples = []
        for i, row in enumerate(dataset):
            question = row["question"]
            if question in seen:
                raise ValueError(f"Repeated GSM8K question at {split}/{i}")
            seen.add(question)
            reference = chat_reference(row["answer"])
            gold = strict_answer(row["answer"])
            if not score_chat(reference, gold)["strict_correct"]:
                raise ValueError(f"Invalid reference at {split}/{i}")
            prompt = tokenizer.encode(QUESTION.format(question=question), add_special_tokens=False).ids
            response = tokenizer.encode(reference, add_special_tokens=False).ids
            if len(prompt) + len(response) > max_length or response[0] != 16002 or response[-1] != 2:
                raise ValueError(f"Unexpected tokenization at {split}/{i}")
            samples.append(Example(i, question, reference, gold, prompt, response))
        examples[split] = samples
    splits = {name: [examples["test" if name == "test" else "train"][i] for i in ids]
              for name, ids in indices.items()}
    return splits, indices


def stats(samples):
    lengths = [len(s.prompt) + len(s.response) for s in samples]
    return {"examples": len(samples), "tokens": sum(lengths),
            "assistant_tokens": sum(len(s.response) for s in samples),
            "median": float(np.median(lengths)), "p95": float(np.percentile(lengths, 95)),
            "max": max(lengths)}


def collate(samples, device):
    width = max(len(s.prompt) + len(s.response) - 1 for s in samples)
    width = (width + 7) // 8 * 8
    inputs, labels = [], []
    for s in samples:
        sequence = s.prompt + s.response
        padding = width - len(sequence) + 1
        inputs.append(sequence[:-1] + [3] * padding)
        # The final prompt position predicts the first assistant token.
        labels.append([-100] * (len(s.prompt) - 1) + s.response + [-100] * padding)
    return torch.tensor(inputs, device=device), torch.tensor(labels, device=device)
