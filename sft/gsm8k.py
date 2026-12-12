"""Local GSM8K main split and fixed four-shot baseline."""

import re
from datasets import load_dataset

from .verifier import strict_answer
from .chat import QUESTION


def clean_answer(text):
    return re.sub(r"<<.*?>>", "", text)


def question(text):
    return f"Question: {text}\nAnswer:"


def chat_reference(text):
    work, number = clean_answer(text).rsplit("####", 1)
    return f"<think>\n{work.strip()}\n</think>\n{number.strip()}</s>"


def prepare(directory, tokenizer, context_length, max_new_tokens, *, chat=False):
    sizes = {"train": 7473, "test": 1319}
    files = {split: str(directory / "main" / f"{split}-00000-of-00001.parquet") for split in sizes}
    data = load_dataset("parquet", data_files=files)
    for split, size in sizes.items():
        if len(data[split]) != size or any(strict_answer(a) is None for a in data[split]["answer"]):
            raise ValueError(f"Unexpected GSM8K {split} size or answer format")

    examples = data["train"].select(range(4))
    if set(examples["question"]).intersection(data["test"]["question"]):
        raise ValueError("Few-shot question found in test split")
    prefix = ""
    for example in examples:
        if chat:
            prefix += QUESTION.format(question=example["question"]) + chat_reference(example["answer"]) + "\n"
            continue
        solution = clean_answer(example["answer"])
        prefix += question(example["question"]) + " " + solution + "\n\n"

    def encode(text):
        if chat:
            return tokenizer.encode(prefix + QUESTION.format(question=text), add_special_tokens=False).ids
        prompt = prefix + question(text)
        return [tokenizer.token_to_id("<s>")] + tokenizer.encode(prompt, add_special_tokens=False).ids

    prompts = [encode(text) for text in data["test"]["question"]]
    if max(map(len, prompts)) + max_new_tokens > context_length:
        raise ValueError("A prompt and its generation budget exceed the context window")
    smoke = [encode(data["train"][i]["question"]) for i in (4, 5)]
    return prefix, data["test"], prompts, smoke
