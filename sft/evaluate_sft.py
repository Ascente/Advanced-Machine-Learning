"""Shared distributed zero-shot generation for SFT validation and final evaluation."""

import argparse
import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn import functional as F
from tokenizers import Tokenizer

from pretrain.model import ModelConfig, TransformerLM
from .chat import expand_base
from .data import collate, load_examples
from .evaluate_base import summarize, write_json
from .generation import Decoder
from .verifier import score_chat


def setup():
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    return device


def load_model(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if saved["model_config"]["vocab_size"] == 16000:
        model, tokenizer = expand_base(saved)
    else:
        tokenizer = Tokenizer.from_str(saved["tokenizer_json"])
        model = TransformerLM(ModelConfig(**saved["model_config"]))
        model.load_state_dict(saved["model"])
    return model.to(device).eval(), tokenizer, saved["step"]


def prepare_inference(model):
    """Materialize the same BF16 linear weights autocast would use on each forward."""
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            module.bfloat16()


def loss_sum(model, samples, device, precision="bf16"):
    inputs, labels = collate(samples, device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=precision == "bf16"):
        logits = model(inputs)
        return F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=-100, reduction="sum")


@torch.no_grad()
def validate_loss(model, samples, device, batch_size=16, precision="bf16"):
    shard = samples[dist.get_rank()::dist.get_world_size()]
    totals = torch.zeros(2, dtype=torch.float64, device=device)
    for start in range(0, len(shard), batch_size):
        batch = shard[start:start + batch_size]
        totals[0] += loss_sum(model, batch, device, precision)
        totals[1] += sum(len(s.response) for s in batch)
    dist.all_reduce(totals)
    loss = (totals[0] / totals[1]).item()
    return {"loss": loss, "ppl": math.exp(loss), "tokens": int(totals[1])}


def generate(model, tokenizer, samples, directory, step, batch_size=32, max_new_tokens=320):
    rank, world = dist.get_rank(), dist.get_world_size()
    shard = samples[rank::world]
    local = []
    # Capture anew after every training interval so cached BF16 weights are current.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
        decoder = Decoder(model, tokenizer, batch_size, chat=True)
        for start in range(0, len(shard), batch_size):
            batch = shard[start:start + batch_size]
            outputs = decoder.generate([s.prompt for s in batch], max_new_tokens)
            for s, (text, length, stop) in zip(batch, outputs, strict=True):
                local.append({"index": s.index, "question": s.question, "gold": s.gold,
                              "reference": s.reference, "output": text, "answer_tokens": length,
                              "stop": stop, **score_chat(text, s.gold)})
        del decoder
    stream.synchronize()
    gathered = [None] * world
    dist.all_gather_object(gathered, local)
    rows = sorted((row for group in gathered for row in group), key=lambda row: row["index"])
    if [r["index"] for r in rows] != [s.index for s in samples]:
        raise ValueError("Incomplete or duplicate evaluation samples")
    result = summarize(rows)
    if rank == 0:
        directory.mkdir(parents=True, exist_ok=True)
        temporary = directory / "predictions.tmp"
        with temporary.open("w") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
        temporary.replace(directory / "predictions.jsonl")
        write_json(directory / "summary.json", {"step": step, **result})
        print(directory, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    device = setup()
    config = json.loads((args.run / "config.json").read_text())
    output = args.run / "evaluation"
    for checkpoint, tasks in [(config["checkpoint"], [("test", "base_zero_shot")]),
                              (args.run / "best.pt", [("test", "test"), ("train", "train")])]:
        model, tokenizer, step = load_model(checkpoint, device)
        prepare_inference(model)
        splits, indices = load_examples(Path(config["data_dir"]), tokenizer, config["seed"], config["max_length"])
        if indices != json.loads((args.run / "split_indices.json").read_text()):
            raise ValueError("Split mismatch")
        for split, name in tasks:
            generate(model, tokenizer, splits[split], output / name, step,
                     config["generation_batch_size"], config["max_new_tokens"])
        del model
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
