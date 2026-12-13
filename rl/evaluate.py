"""Evaluate the exported native checkpoint with the exact SFT metrics."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import pyarrow.parquet as pq
import torch
import torch.distributed as dist
from tokenizers import Tokenizer

from pretrain.data import PackedDataset
from pretrain.evaluate import evaluate
from sft.evaluate_base import write_json
from sft.evaluate_ppl import PackedAttention
from sft.evaluate_sft import generate, load_model, prepare_inference, setup


def split(directory, name):
    return [SimpleNamespace(**row) for row in pq.read_table(Path(directory)/f"{name}.parquet").to_pylist()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    cfg = json.loads((args.run / "config.json").read_text())
    device = setup()
    model, tokenizer, step = load_model(args.run / "best.pt", device)
    prepare_inference(model)
    out = args.run / "evaluation"
    generate(model, tokenizer, split(cfg["data_dir"], "test"), out / "test", step,
             cfg["generation_batch_size"], cfg["max_new_tokens"])
    for block in model.blocks:
        block.attn = PackedAttention(block.attn)
    results = {}
    for name in ("TinyStories", "FineWeb-Edu"):
        directory = Path(cfg["pretrain_data"]) / name / "packed-1024"
        data = PackedDataset(directory, "validation")
        original = Tokenizer.from_file(str(directory / "tokenizer.json"))
        if any(tokenizer.token_to_id(t) != i for t, i in original.get_vocab().items()):
            raise ValueError("Mismatched token IDs")
        result = evaluate(model, data, device, batch_size=32, precision="bf16")
        expected = data.metadata["splits"]["validation"]
        if (result["tokens"], result["blocks"]) != (expected["scored_tokens"], expected["blocks"]):
            raise ValueError("Incomplete validation")
        results[name] = dict(result, step=step)
        if dist.get_rank() == 0:
            print(name, result)
            (out / "ppl").mkdir(exist_ok=True)
            write_json(out / "ppl/summary.json", results)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
