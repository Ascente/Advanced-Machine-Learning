"""Measure forgetting on both complete HW1 validation splits."""

import argparse
import json
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn import functional as F
from tokenizers import Tokenizer

from pretrain.data import PackedDataset
from pretrain.evaluate import evaluate
from .evaluate_base import write_json
from .evaluate_sft import load_model, prepare_inference, setup


class PackedAttention(torch.nn.Module):
    """Use SDPA for full validation, preserving the model's document and causal mask."""

    def __init__(self, attention):
        super().__init__()
        self.attention = attention

    def forward(self, x, attention_mask):
        attention = self.attention
        batch, length, width = x.shape
        q, k, v = [p.view(batch, length, attention.n_heads, attention.head_dim).transpose(1, 2)
                   for p in attention.qkv(x).chunk(3, dim=-1)]
        q, k = attention.rope(q, k)
        # TransformerLM marks blocked positions True, while SDPA marks allowed positions True.
        output = F.scaled_dot_product_attention(q, k, v, attn_mask=~attention_mask)
        return attention.out_proj(output.transpose(1, 2).reshape(batch, length, width))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    device = setup()
    config = json.loads((args.run / "config.json").read_text())
    output = args.run / "evaluation" / "ppl"
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    for stage, checkpoint in [("base", config["checkpoint"]), ("sft", args.run / "best.pt")]:
        model, tokenizer, step = load_model(checkpoint, device)
        prepare_inference(model)
        for block in model.blocks:
            block.attn = PackedAttention(block.attn)
        for name in ("TinyStories", "FineWeb-Edu"):
            directory = Path(config["data_dir"]).parent / name / "packed-1024"
            data = PackedDataset(directory, "validation")
            original = Tokenizer.from_file(str(directory / "tokenizer.json"))
            if any(tokenizer.token_to_id(token) != i for token, i in original.get_vocab().items()):
                raise ValueError(f"Token mapping mismatch for {name}")
            result = evaluate(model, data, device, batch_size=32, precision="bf16")
            expected = data.metadata["splits"]["validation"]
            if result["tokens"] != expected["scored_tokens"] or result["blocks"] != expected["blocks"]:
                raise ValueError(f"Incomplete validation for {name}")
            result.update(step=step, checkpoint=str(checkpoint), vocab_size=model.config.vocab_size)
            results.setdefault(name, {})[stage] = result
            if dist.get_rank() == 0:
                print(name, stage, result)
                write_json(output / f"{name}-{stage}.json", result)
        del model
    for values in results.values():
        values["change_percent"] = 100 * (values["sft"]["ppl"] / values["base"]["ppl"] - 1)
    if dist.get_rank() == 0:
        write_json(output / "summary.json", results)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
