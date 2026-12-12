"""HW2 vocabulary expansion and shared dialogue format."""

import os
from pathlib import Path
import torch
from tokenizers import Tokenizer

from pretrain.model import ModelConfig, TransformerLM

SPECIAL = ["<|user|>", "<|assistant|>", "<think>", "</think>"] + [
    f"<|reserved_{i}|>" for i in range(4)
]
QUESTION = "<s><|user|>\n{question}\n<|assistant|>\n"
TOKENIZER_PATH = Path("/user-data/chaojh26/sft/tokenizer/tokenizer.json")


def expand_base(saved):
    tokenizer = Tokenizer.from_str(saved["tokenizer_json"])
    size = tokenizer.get_vocab_size()
    if size != 16000 or tokenizer.add_special_tokens(SPECIAL) != 8:
        raise ValueError("Expected the HW1 tokenizer with 16,000 tokens")
    for index, token in enumerate(SPECIAL, size):
        if tokenizer.encode(token, add_special_tokens=False).ids != [index]:
            raise ValueError(f"Invalid token ID for {token}")
    config = ModelConfig(**{**saved["model_config"], "vocab_size": size + len(SPECIAL)})
    weights = saved["model"].copy()
    for name in ("token_embedding.weight", "lm_head.weight"):
        original = weights[name]
        mean = original.float().mean(dim=0, keepdim=True).to(original.dtype)
        weights[name] = torch.cat([original, mean.expand(len(SPECIAL), -1)])
    model = TransformerLM(config)
    model.load_state_dict(weights, strict=True)
    return model, tokenizer


def save_tokenizer(tokenizer, path=TOKENIZER_PATH):
    # Both GPU workers publish the same tokenizer. Never replace another vocabulary.
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        tokenizer.save(str(temp))
        try:
            os.link(temp, path)
        except FileExistsError:
            if Tokenizer.from_file(str(path)).to_str() != tokenizer.to_str():
                raise ValueError(f"Conflicting tokenizer at {path}")
    finally:
        temp.unlink(missing_ok=True)
